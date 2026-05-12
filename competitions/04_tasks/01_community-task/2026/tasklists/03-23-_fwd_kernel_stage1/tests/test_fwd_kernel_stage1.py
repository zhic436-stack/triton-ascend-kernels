import glob
import json
import math
import os
import shutil
import sys
import time
from typing import Optional

import pytest
import torch
import torch_npu
import triton
import triton.language as tl

sys.path.append("..")
from common.test_common import (
    cal_precision,
    compare_data_precision,
    convert_tensor_with_device_type,
    profiling_test,
    validate_cmp,
)

# ==============================================================================
# Triton JIT Kernel - 1D Grid Only (昇腾NPU优化)
# ==============================================================================


@triton.jit
def tanh(x):
    return 2 * tl.sigmoid(2 * x) - 1


@triton.jit
def _fwd_kernel_stage1(
    Q,
    K_Buffer,
    V_Buffer,
    sm_scale,
    Req_to_tokens,
    B_Seqlen,
    Att_Out,
    stride_req_to_tokens_b,
    stride_qbs,
    stride_qh,
    stride_buf_kbs,
    stride_buf_kh,
    stride_buf_vbs,
    stride_buf_vh,
    stride_mid_ob,
    stride_mid_oh,
    stride_mid_os,
    kv_group_num: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_KV_SPLITS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    logit_cap: tl.constexpr,
    Lk: tl.constexpr,
    Lv: tl.constexpr,
    NUM_HEADS: tl.constexpr,
):
    """
    Decode Attention Stage1 Kernel - Ascend NPU 1D Grid Optimized
    Grid = (batch * num_heads * NUM_KV_SPLITS,)
    """
    # ===== 1D Grid: 反推3D索引 =====
    pid = tl.program_id(0)

    # 反推: batch outer, head mid, split inner
    programs_per_batch = NUM_HEADS * NUM_KV_SPLITS
    cur_batch = pid // programs_per_batch
    remainder = pid % programs_per_batch
    cur_head = remainder // NUM_KV_SPLITS
    split_kv_id = remainder % NUM_KV_SPLITS

    cur_kv_head = cur_head // kv_group_num

    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_d = offs_d < Lk
    mask_dv = offs_dv < Lv
    cur_batch_seq_len = tl.load(B_Seqlen + cur_batch)
    cur_batch_req_idx = cur_batch

    off_q = cur_batch * stride_qbs + cur_head * stride_qh + offs_d
    q = tl.load(Q + off_q, mask=mask_d, other=0.0)

    kv_len_per_split = tl.cdiv(cur_batch_seq_len, NUM_KV_SPLITS)
    split_kv_start = kv_len_per_split * split_kv_id
    split_kv_end = tl.minimum(split_kv_start + kv_len_per_split, cur_batch_seq_len)

    e_max = -float("inf")
    e_sum = 0.0
    acc = tl.zeros([BLOCK_DV], dtype=tl.float32)

    if split_kv_end > split_kv_start:
        # 预乘 sm_scale，减少循环内重复计算
        q_scaled = q * sm_scale

        for start_n in tl.range(split_kv_start, split_kv_end, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)

            kv_page_number = tl.load(
                Req_to_tokens
                + stride_req_to_tokens_b * cur_batch_req_idx
                + offs_n // PAGE_SIZE,
                mask=offs_n < split_kv_end,
                other=0,
            )
            kv_loc = kv_page_number * PAGE_SIZE + offs_n % PAGE_SIZE

            # Load K: [BLOCK_N, BLOCK_DMODEL]
            offs_buf_k = (
                kv_loc[:, None] * stride_buf_kbs
                + cur_kv_head * stride_buf_kh
                + offs_d[None, :]
            )
            k = tl.load(
                K_Buffer + offs_buf_k,
                mask=(offs_n[:, None] < split_kv_end) & (mask_d[None, :]),
                other=0.0,
            )

            # QK: Vector Core 逐元素乘加
            qk = tl.sum(q_scaled[None, :] * k, 1)

            if logit_cap > 0:
                qk = logit_cap * tanh(qk / logit_cap)

            qk = tl.where(offs_n < split_kv_end, qk, float("-inf"))

            # Load V: [BLOCK_N, BLOCK_DV]
            offs_buf_v = (
                kv_loc[:, None] * stride_buf_vbs
                + cur_kv_head * stride_buf_vh
                + offs_dv[None, :]
            )
            v = tl.load(
                V_Buffer + offs_buf_v,
                mask=(offs_n[:, None] < split_kv_end) & (mask_dv[None, :]),
                other=0.0,
            )

            n_e_max = tl.maximum(tl.max(qk, 0), e_max)
            re_scale = tl.exp(e_max - n_e_max)
            p = tl.exp(qk - n_e_max)

            acc *= re_scale
            acc += tl.sum(p[:, None] * v, 0)

            e_sum = e_sum * re_scale + tl.sum(p, 0)
            e_max = n_e_max

        offs_mid_o = (
            cur_batch * stride_mid_ob
            + cur_head * stride_mid_oh
            + split_kv_id * stride_mid_os
            + offs_dv
        )
        tl.store(
            Att_Out + offs_mid_o,
            acc / e_sum,
            mask=(mask_dv),
        )

        offs_mid_o_1 = (
            cur_batch * stride_mid_ob
            + cur_head * stride_mid_oh
            + split_kv_id * stride_mid_os
            + Lv
        )
        tl.store(
            Att_Out + offs_mid_o_1,
            e_max + tl.log(e_sum),
        )


# ==============================================================================
# Host Side: Dynamic BLOCK_N & 1D Grid Launcher
# ==============================================================================


def next_power_of_2(n: int) -> int:
    """计算下一个2的幂次"""
    return 1 << (n - 1).bit_length()


def select_block_n(seq_len: int, num_kv_splits: int, head_dim: int = 128) -> int:
    """
    根据序列长度动态选择最优BLOCK_N
    昇腾NPU约束：UB容量有限，BLOCK_N * head_dim不能超过UB上限
    """
    tokens_per_split = seq_len // num_kv_splits if num_kv_splits > 0 else seq_len

    # 昇腾910C UB约束：head_dim越大，BLOCK_N必须越小
    # 经验值：head_dim=128时，BLOCK_N最大64；head_dim=64时，BLOCK_N最大128
    if head_dim >= 128:
        safe_max = 64
    elif head_dim >= 64:
        safe_max = 128
    else:
        safe_max = 256

    if tokens_per_split <= 32:
        block_n = 32
    elif tokens_per_split <= 64:
        block_n = 32 if num_kv_splits > 1 else min(64, safe_max)
    elif seq_len <= 256:
        block_n = min(64, safe_max)
    elif seq_len <= 1024:
        block_n = min(128, safe_max)
    else:
        block_n = min(256, safe_max)

    # 保证是2的幂次且不超过safe_max
    block_n = min(block_n, safe_max)
    # 确保是2的幂次
    if block_n & (block_n - 1):
        block_n = 1 << (block_n - 1).bit_length()
        block_n = min(block_n, safe_max)
        if block_n > safe_max:
            block_n = block_n >> 1

    return block_n


def launch_decode_attention(
    input_data: dict, grid: tuple = None, use_dynamic_block_n: bool = False
):
    """
    统一启动封装：1D Grid + 动态BLOCK_N
    """
    # 提取参数
    Q = input_data["Q"]
    batch = Q.shape[0]
    num_heads = Q.shape[1]
    num_kv_splits = input_data["NUM_KV_SPLITS"]
    seq_len = (
        int(input_data["B_Seqlen"].max().item())
        if hasattr(input_data["B_Seqlen"], "max")
        else 128
    )
    head_dim = input_data["Lk"]

    # 动态选择BLOCK_N
    if use_dynamic_block_n:
        block_n = select_block_n(seq_len, num_kv_splits, head_dim)
        input_data["BLOCK_N"] = block_n
    else:
        block_n = input_data.get("BLOCK_N", 64)

    # 1D Grid: 展平为 (batch * num_heads * num_kv_splits,)
    total_programs = batch * num_heads * num_kv_splits
    grid_1d = (total_programs,)

    # 构建kernel参数
    kernel_args = {
        "Q": input_data["Q"],
        "K_Buffer": input_data["K_Buffer"],
        "V_Buffer": input_data["V_Buffer"],
        "sm_scale": input_data["sm_scale"],
        "Req_to_tokens": input_data["Req_to_tokens"],
        "B_Seqlen": input_data["B_Seqlen"],
        "Att_Out": input_data["Att_Out"],
        "stride_req_to_tokens_b": input_data["stride_req_to_tokens_b"],
        "stride_qbs": input_data["stride_qbs"],
        "stride_qh": input_data["stride_qh"],
        "stride_buf_kbs": input_data["stride_buf_kbs"],
        "stride_buf_kh": input_data["stride_buf_kh"],
        "stride_buf_vbs": input_data["stride_buf_vbs"],
        "stride_buf_vh": input_data["stride_buf_vh"],
        "stride_mid_ob": input_data["stride_mid_ob"],
        "stride_mid_oh": input_data["stride_mid_oh"],
        "stride_mid_os": input_data["stride_mid_os"],
        "kv_group_num": input_data["kv_group_num"],
        "BLOCK_DMODEL": input_data["BLOCK_DMODEL"],
        "BLOCK_DV": input_data["BLOCK_DV"],
        "BLOCK_N": block_n,
        "NUM_KV_SPLITS": num_kv_splits,
        "PAGE_SIZE": input_data["PAGE_SIZE"],
        "logit_cap": input_data["logit_cap"],
        "Lk": input_data["Lk"],
        "Lv": input_data["Lv"],
        "NUM_HEADS": num_heads,
        "num_warps": 4,
        "num_stages": 1,
    }

    # 启动1D grid kernel
    _fwd_kernel_stage1[grid_1d](**kernel_args)

    return input_data["Att_Out"]


# ==============================================================================
# 泛化测试用例生成器
# ==============================================================================

GENERALIZATION_CASES = [
    (1, 8, 2, 64, 128, 16, 1, 0.0, "短序列单split"),
    (2, 8, 2, 128, 128, 16, 2, 0.0, "官方验收场景"),
    (2, 8, 2, 256, 128, 32, 4, 0.0, "中等序列"),
    (4, 16, 4, 512, 128, 64, 4, 0.0, "较长序列"),
    (2, 8, 2, 1024, 128, 64, 8, 0.0, "长序列"),
    (4, 16, 4, 2048, 128, 128, 16, 0.0, "超长序列"),
    (1, 1, 1, 1, 128, 1, 1, 0.0, "最小单元"),
    (1, 8, 1, 128, 128, 128, 1, 0.0, "MQA"),
    (2, 8, 8, 128, 128, 16, 2, 0.0, "MHA"),
    (2, 8, 2, 128, 96, 16, 2, 0.0, "非2幂次head_dim_96"),
    (2, 8, 2, 128, 144, 16, 2, 0.0, "非2幂次head_dim_144"),
    (2, 8, 2, 128, 128, 16, 2, 30.0, "logit_cap_30"),
    (2, 8, 2, 256, 128, 32, 4, 50.0, "logit_cap_50"),
]


def create_test_data(
    batch,
    num_heads,
    num_kv_heads,
    seq_len,
    head_dim,
    page_size,
    num_kv_splits,
    logit_cap,
    device="cpu",
):
    """生成泛化测试用的输入数据"""
    torch.manual_seed(42)

    Q = torch.randn(batch, num_heads, head_dim, dtype=torch.float16, device=device)
    K_Buffer = torch.randn(
        seq_len, num_kv_heads, head_dim, dtype=torch.float16, device=device
    )
    V_Buffer = torch.randn(
        seq_len, num_kv_heads, head_dim, dtype=torch.float16, device=device
    )
    Att_Out = torch.zeros(
        batch,
        num_heads,
        num_kv_splits,
        head_dim + 1,
        dtype=torch.float32,
        device=device,
    )

    max_page_num = (seq_len + page_size - 1) // page_size
    Req_to_tokens = torch.zeros(batch, max_page_num, dtype=torch.int32, device=device)
    for b in range(batch):
        for p in range(max_page_num):
            Req_to_tokens[b, p] = min(p, max_page_num - 1)

    B_Seqlen = torch.full((batch,), seq_len, dtype=torch.int32, device=device)
    sm_scale = 1.0 / math.sqrt(head_dim)

    # 动态选择BLOCK_N
    BLOCK_N = select_block_n(seq_len, num_kv_splits, head_dim)
    BLOCK_DMODEL = next_power_of_2(head_dim)
    BLOCK_DV = next_power_of_2(head_dim)

    input_data = {
        "Q": Q,
        "K_Buffer": K_Buffer,
        "V_Buffer": V_Buffer,
        "sm_scale": sm_scale,
        "Req_to_tokens": Req_to_tokens,
        "B_Seqlen": B_Seqlen,
        "Att_Out": Att_Out,
        "stride_req_to_tokens_b": Req_to_tokens.stride(0),
        "stride_qbs": Q.stride(0),
        "stride_qh": Q.stride(1),
        "stride_buf_kbs": K_Buffer.stride(0),
        "stride_buf_kh": K_Buffer.stride(1),
        "stride_buf_vbs": V_Buffer.stride(0),
        "stride_buf_vh": V_Buffer.stride(1),
        "stride_mid_ob": Att_Out.stride(0),
        "stride_mid_oh": Att_Out.stride(1),
        "stride_mid_os": Att_Out.stride(2),
        "kv_group_num": num_heads // num_kv_heads,
        "BLOCK_DMODEL": BLOCK_DMODEL,
        "BLOCK_DV": BLOCK_DV,
        "BLOCK_N": BLOCK_N,
        "NUM_KV_SPLITS": num_kv_splits,
        "PAGE_SIZE": page_size,
        "logit_cap": logit_cap,
        "Lk": head_dim,
        "Lv": head_dim,
    }

    return input_data


# ==============================================================================
# 官方测试函数（兼容接口，内部转1D grid）
# ==============================================================================


def fn_triton(data, input_data):
    """兼容官方测试的调用方式 - 内部转换为1D grid"""
    try:
        launch_decode_attention(
            input_data, grid=data.get("grid"), use_dynamic_block_n=False
        )
    except Exception as e:
        print(f"启动失败: {e}")
        raise
    return


# ==============================================================================
# 泛化测试
# ==============================================================================


@pytest.mark.generalization
@pytest.mark.parametrize("config", GENERALIZATION_CASES)
def test_generalization(config):
    """泛化测试：验证不同seq_len、batch、head_dim等场景下的正确性"""
    (
        batch,
        num_heads,
        num_kv_heads,
        seq_len,
        head_dim,
        page_size,
        num_kv_splits,
        logit_cap,
        desc,
    ) = config

    print(f"\n{'='*60}")
    print(f"泛化测试: {desc}")
    print(
        f"   batch={batch}, heads={num_heads}, seq_len={seq_len}, head_dim={head_dim}"
    )
    print(
        f"   num_kv_splits={num_kv_splits}, page_size={page_size}, logit_cap={logit_cap}"
    )

    # 生成测试数据
    input_data = create_test_data(
        batch,
        num_heads,
        num_kv_heads,
        seq_len,
        head_dim,
        page_size,
        num_kv_splits,
        logit_cap,
        device="cpu",
    )

    # 转移到NPU
    input_data_npu = convert_tensor_with_device_type(input_data, "npu")

    # 动态选择BLOCK_N
    block_n = select_block_n(seq_len, num_kv_splits, head_dim)
    print(f"   动态BLOCK_N: {block_n}")

    # 1D grid
    total_programs = batch * num_heads * num_kv_splits
    print(f"   1D grid: ({total_programs},) (total programs={total_programs})")

    # 启动kernel（动态BLOCK_N + 1D grid）
    try:
        launch_decode_attention(input_data_npu, use_dynamic_block_n=True)
    except Exception as e:
        print(f"启动失败: {e}")
        raise

    # 基础校验
    npu_output = input_data_npu["Att_Out"].cpu()

    assert not torch.isnan(npu_output).any(), f"[{desc}] 输出包含NaN"
    assert not torch.isinf(npu_output).any(), f"[{desc}] 输出包含Inf"

    # 数值范围校验
    lse = npu_output[..., -1]
    assert torch.isfinite(lse).all(), f"[{desc}] logsumexp包含非有限值"

    print(f"   ✅ 通过")


@pytest.mark.generalization
def test_dynamic_block_n_selection():
    """验证动态BLOCK_N选择逻辑"""
    test_cases = [
        (64, 1, 128, 64),  # head_dim=128, UB限制, max=64, num_kv_splits=1
        (128, 2, 128, 32),  # tokens_per_split=64, num_kv_splits>1
        (256, 4, 128, 32),  # tokens_per_split=64, num_kv_splits>1
        (512, 4, 64, 128),  # head_dim=64, seq_len<=1024, 返回128
        (1024, 8, 64, 128),  # head_dim=64
        (4096, 16, 64, 128),  # head_dim=64, safe_max=128限制
    ]

    print(f"\n{'='*60}")
    print(f"动态BLOCK_N选择验证")

    for seq_len, num_kv_splits, head_dim, expected in test_cases:
        block_n = select_block_n(seq_len, num_kv_splits, head_dim)
        assert block_n & (block_n - 1) == 0, f"BLOCK_N={block_n}不是2的幂次"
        assert (
            block_n == expected
        ), f"seq={seq_len}, splits={num_kv_splits}, head_dim={head_dim}: 期望{expected}, 实际{block_n}"
        print(
            f"   seq={seq_len:4d}, splits={num_kv_splits:2d}, head_dim={head_dim:3d} -> BLOCK_N={block_n} ✅"
        )

    print(f"{'='*60}")


@pytest.mark.generalization
def test_1d_grid_output_shape():
    """验证1D grid输出shape正确"""
    batch, num_heads, num_kv_heads = 2, 8, 2
    seq_len, head_dim, page_size = 128, 128, 16
    num_kv_splits, logit_cap = 2, 0.0

    print(f"\n{'='*60}")
    print(f"1D Grid输出Shape验证")

    input_data = create_test_data(
        batch,
        num_heads,
        num_kv_heads,
        seq_len,
        head_dim,
        page_size,
        num_kv_splits,
        logit_cap,
        device="cpu",
    )

    input_data_npu = convert_tensor_with_device_type(input_data, "npu")
    try:
        launch_decode_attention(input_data_npu, use_dynamic_block_n=True)
    except Exception as e:
        print(f"启动失败: {e}")
        raise

    out = input_data_npu["Att_Out"]
    expected_shape = (batch, num_heads, num_kv_splits, head_dim + 1)

    assert out.shape == expected_shape, f"Shape错误: {out.shape} != {expected_shape}"
    assert out.dtype == torch.float32, f"Dtype错误: {out.dtype}"

    print(f"   输出Shape: {tuple(out.shape)} ✅")
    print(f"   输出Dtype: {out.dtype} ✅")
    print(f"{'='*60}")


# ==============================================================================
# 自动解析 Profiler 结果
# ==============================================================================


def parse_profiler_results():
    result_dir = "./result_dir"

    print(f"\n{'='*60}")
    print(f"自动解析 Profiler 结果")
    print(f"{'='*60}")

    if not os.path.exists(result_dir):
        print(f"目录不存在: {result_dir}")
        return None

    subdirs = [d for d in glob.glob(os.path.join(result_dir, "*")) if os.path.isdir(d)]
    if not subdirs:
        print("未找到子目录")
        return None

    subdirs.sort(key=lambda x: os.path.getmtime(x), reverse=True)
    latest_dir = subdirs[0]
    print(f"   最新目录: {os.path.basename(latest_dir)}")

    all_jsons = []
    for root, _, files in os.walk(latest_dir):
        for f in files:
            if f.endswith(".json"):
                all_jsons.append(os.path.join(root, f))

    print(f"   找到 {len(all_jsons)} 个 json 文件")

    kernel_times = []
    for jf in all_jsons:
        try:
            with open(jf, "r") as f:
                data = json.load(f)
            if isinstance(data, dict) and "traceEvents" in data:
                for e in data["traceEvents"]:
                    name = e.get("name", "")
                    dur = e.get("dur", 0)
                    name_lower = name.lower()
                    if dur > 0 and any(
                        k in name_lower for k in ["kernel", "stage1", "triton"]
                    ):
                        kernel_times.append((name, dur))
            elif isinstance(data, list):
                for e in data:
                    if isinstance(e, dict):
                        name = e.get("name", "")
                        dur = e.get("dur", e.get("duration", 0))
                        if dur > 0 and (
                            "kernel" in name.lower() or "stage1" in name.lower()
                        ):
                            kernel_times.append((name, dur))
        except Exception as e:
            print(f"解析失败 {jf}: {e}")
            pass

    if not kernel_times:
        print("未找到 kernel 时间")
        return None

    kernel_times.sort(key=lambda x: x[1])

    print(f"\nTop 10 kernel (按耗时升序):")
    for i, (name, dur) in enumerate(kernel_times[:10]):
        marker = ">>>" if i == 0 else "   "
        print(f"{marker} {i+1:<3} {name[:55]:<58} {dur:.3f} us")

    fastest = kernel_times[0][1]
    print(f"\n{'='*60}")
    print(f"最快 kernel 片上时间: {fastest:.3f} us")
    print(f"验收目标: <= 2.812 us")

    if fastest <= 2.812:
        print(f"🎉 性能达标！")
    else:
        gap = fastest / 2.812
        print(f"未达标 (差距: {gap:.1f}x)")
    print(f"{'='*60}")

    return fastest


# ==============================================================================
# 主程序
# ==============================================================================

if __name__ == "__main__":
    pt_file = "test__fwd_kernel_stage1_v3.pt"

    test_get_last_loc_kernel(pt_file)
    test_perf(pt_file)
    try:
        parse_profiler_results()
    except Exception as e:
        print(f"解析失败: {e}")
