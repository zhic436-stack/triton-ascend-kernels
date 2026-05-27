import sys
import os
from typing import Optional
import pytest
import torch
import triton
import triton.language as tl
import torch_npu

sys.path.append("..")
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from test_common import (
    convert_tensor_with_device_type,
    profiling_test,
    validate_cmp,
    cal_precision,
    compare_data_precision,
)


@triton.jit
def _linear_attn_decode_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    kv_cache_ptr,
    slope_rate,
    slot_idx,
    output_ptr,
    D: tl.constexpr,
    qkv_b_stride,
    qkv_h_stride,
    cache_b_stride,
    cache_h_stride,
    cache_d0_stride,
    cache_d1_stride,
    BLOCK_SIZE: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    head_idx = tl.program_id(1)

    slot_id = tl.load(slot_idx + batch_idx)
    if slot_id == -1:
        return

    qkv_base = batch_idx * qkv_b_stride + head_idx * qkv_h_stride
    cache_base = slot_id * cache_b_stride + head_idx * cache_h_stride

    slope_h = tl.load(slope_rate + head_idx)

    ratio_exp = tl.exp(-slope_h)

    # ==========================================
    # 分支 1：D ≤ BLOCK_SIZE（一次性计算，全速）
    # ==========================================
    if D <= BLOCK_SIZE:
        # 维度寻址构造
        d_offs = tl.arange(0, D)
        kv_offs = d_offs[:, None] * cache_d0_stride + d_offs[None, :] * cache_d1_stride

        # 边界掩码
        d_mask = d_offs < D
        kv_mask = d_mask[:, None] & d_mask[None, :]

        # 加载数据
        q = tl.load(q_ptr + qkv_base + d_offs, mask=d_mask, other=0.0)
        k = tl.load(k_ptr + qkv_base + d_offs, mask=d_mask, other=0.0)
        v = tl.load(v_ptr + qkv_base + d_offs, mask=d_mask, other=0.0)
        kv_cache_old = tl.load(
            kv_cache_ptr + cache_base + kv_offs, mask=kv_mask, other=0.0
        )

        # KV 外积 + Cache 更新
        kv_outer = k[:, None] * v[None, :]
        kv_new = kv_outer + ratio_exp * kv_cache_old

        # 注意力输出
        output = tl.sum(q[:, None].to(tl.float32) * kv_new, axis=0)

        # 结果写回
        tl.store(kv_cache_ptr + cache_base + kv_offs, kv_new, mask=kv_mask)
        tl.store(output_ptr + qkv_base + d_offs, output, mask=d_mask)

    # ==========================================
    # 分支 2：D > BLOCK_SIZE（分块循环处理）
    # ==========================================
    else:
        # --------------------------
        # 第一步：分块更新 KV 缓存
        # --------------------------
        for j_start in range(0, D, BLOCK_SIZE):
            j_offs = j_start + tl.arange(0, BLOCK_SIZE)
            j_mask = j_offs < D
            v_j = tl.load(v_ptr + qkv_base + j_offs, mask=j_mask, other=0.0)

            for i_start in range(0, D, BLOCK_SIZE):
                i_offs = i_start + tl.arange(0, BLOCK_SIZE)
                i_mask = i_offs < D
                k_i = tl.load(k_ptr + qkv_base + i_offs, mask=i_mask, other=0.0)

                # 分块 KV 地址
                kv_offs = (
                    i_offs[:, None] * cache_d0_stride
                    + j_offs[None, :] * cache_d1_stride
                )
                kv_mask = i_mask[:, None] & j_mask[None, :]
                kv_cache_old = tl.load(
                    kv_cache_ptr + cache_base + kv_offs, mask=kv_mask, other=0.0
                )

                # KV 外积 + 衰减更新
                kv_outer = k_i[:, None] * v_j[None, :]
                kv_new = kv_outer + ratio_exp * kv_cache_old

                # 写回 KV
                tl.store(kv_cache_ptr + cache_base + kv_offs, kv_new, mask=kv_mask)

        # --------------------------
        # 第二步：分块计算输出
        # --------------------------
        q_full = tl.load(
            q_ptr + qkv_base + tl.arange(0, D), mask=tl.arange(0, D) < D, other=0.0
        )

        for j_start in range(0, D, BLOCK_SIZE):
            j_offs = j_start + tl.arange(0, BLOCK_SIZE)
            j_mask = j_offs < D

            # 按列分块读取 KV
            kv_col = tl.load(
                kv_cache_ptr
                + cache_base
                + tl.arange(0, D)[:, None] * cache_d0_stride
                + j_offs[None, :] * cache_d1_stride,
                mask=(tl.arange(0, D)[:, None] < D) & (j_offs[None, :] < D),
                other=0.0,
            )

            # 输出计算
            output_j = tl.sum(q_full[:, None].to(tl.float32) * kv_col, axis=0)
            tl.store(output_ptr + qkv_base + j_offs, output_j, mask=j_mask)


def launch_linear_attn_decode_kernel(input_data):
    q = input_data["q_ptr"]
    B, H = q.shape[0], q.shape[1]
    grid = (B, H)
    input_data["BLOCK_SIZE"] = 64
    _linear_attn_decode_kernel[grid](**input_data)


def fn_triton(data, input_data):

    launch_linear_attn_decode_kernel(input_data)


@pytest.mark.functiontest
def test_context_fwd_kernel(ptfile_path):
    try:
        data = torch.load(
            ptfile_path, map_location=torch.device("cpu"), weights_only=False
        )
    except Exception as e:
        pytest.fail(f"load file {ptfile_path} failed: {str(e)}")

    input_data = convert_tensor_with_device_type(data["input_data"], device_type="npu")
    fn_triton(data, input_data)

    try:
        compare_data_precision(data["gpu_output"], input_data, device_type="cpu")
        print("pass")
    except ValueError as e:
        pytest.fail(f"The testcase failed")


@pytest.mark.perftest
def test_perf(ptfile_path):
    try:
        data = torch.load(
            ptfile_path, map_location=torch.device("cpu"), weights_only=False
        )
    except Exception as e:
        pytest.fail(f"load file {ptfile_path} failed: {str(e)}")

    input_data = convert_tensor_with_device_type(data["input_data"], device_type="npu")
    profiling_test(fn_triton, (data, input_data))


if __name__ == "__main__":

    test_context_fwd_kernel("test_linear_attn_decode_kernel_v2.pt")

    test_perf("test_linear_attn_decode_kernel_v2.pt")
