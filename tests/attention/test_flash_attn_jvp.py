# Copyright © 2026 Huawei Technologies Co., Ltd.
"""flash_attn_jvp 算子功能测试：triton 实现 vs 纯 torch 参考实现 flash_attn_jvp_ref。

覆盖：exact-tile 快路径（Sq/Sv 被 tile 整除）、masked 回退路径（非整除
边界 shape）、d64/d128 head、fp16/bf16、非标准 D_v（走 fp32 dot 高精度
路径）、显式 exact_tile 覆盖（同 shape 下两条内核结果互拍）。
输出 O 与切线 tO 双输出按 assert_close 全元素判定（atol=2e-2/rtol=2e-2：
tO 是 A+B-rO 消减项，误差相对放大，取 attention 族常用容差的两倍档）。
"""

import pytest
import torch
import torch_npu  # noqa: F401

from triton_ascend_kernels.attention import flash_attn_jvp_fwd

DEV = "npu"
ATOL, RTOL = 2e-2, 2e-2


def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.npu.manual_seed(seed)
    torch.npu.manual_seed_all(seed)


def make_case(b, h, sq, sv, dq, dv, dtype, seed=0):
    """CPU 生成 → 转 dtype/device（与仓库 attention 族测试一致）。"""
    g = torch.Generator().manual_seed(seed)
    q = (torch.randn(b, h, sq, dq, generator=g) * 0.5).to(dtype).to(DEV)
    k = (torch.randn(b, h, sv, dq, generator=g) * 0.5).to(dtype).to(DEV)
    v = (torch.randn(b, h, sv, dv, generator=g) * 0.5).to(dtype).to(DEV)
    tq = (torch.randn(b, h, sq, dq, generator=g) * 0.5).to(dtype).to(DEV)
    tk = (torch.randn(b, h, sv, dq, generator=g) * 0.5).to(dtype).to(DEV)
    tv = (torch.randn(b, h, sv, dv, generator=g) * 0.5).to(dtype).to(DEV)
    return q, k, v, tq, tk, tv


def flash_attn_jvp_ref(q, k, v, tq, tk, tv, sm_scale):
    """纯 torch 参考：FA2 + Algorithm 2 JVP 闭式解（全部 fp32 中间量）。

    S = Q K^T * scale；P = softmax(S)；O = P V
    tS = (tQ K^T + Q tK^T) * scale；H = P ⊙ tS
    A = P tV；B = H V；r = rowsum(H)
    tO = A + B - r[:, None] * O
    """
    qf, kf, vf = q.float(), k.float(), v.float()
    tqf, tkf, tvf = tq.float(), tk.float(), tv.float()
    s = (qf @ kf.transpose(-2, -1)) * sm_scale
    p = s.softmax(dim=-1)
    o = p @ vf
    ts = (tqf @ kf.transpose(-2, -1) + qf @ tkf.transpose(-2, -1)) * sm_scale
    h = p * ts
    a = p @ tvf
    b = h @ vf
    r = h.sum(dim=-1)
    to = a + b - r[..., None] * o
    return o.to(q.dtype), to.to(q.dtype)


def run_case(b, h, sq, sv, dq, dv, dtype, seed=0, **kw):
    q, k, v, tq, tk, tv = make_case(b, h, sq, sv, dq, dv, dtype, seed)
    sm_scale = dq ** (-0.5)
    o, to = flash_attn_jvp_fwd(q, k, v, tq, tk, tv, sm_scale=sm_scale, **kw)
    ro, rto = flash_attn_jvp_ref(q, k, v, tq, tk, tv, sm_scale)
    torch.testing.assert_close(o, ro, atol=ATOL, rtol=RTOL)
    torch.testing.assert_close(to, rto, atol=ATOL, rtol=RTOL)


def test_exact_tile_fp16_d64():
    set_seed()
    run_case(1, 32, 128, 128, 64, 64, torch.float16)


def test_exact_tile_bf16_d128():
    set_seed()
    run_case(2, 8, 256, 256, 128, 128, torch.bfloat16)


def test_exact_tile_multi_head_bf16():
    set_seed()
    run_case(2, 16, 512, 512, 64, 64, torch.bfloat16, seed=1)


def test_masked_tail_query():
    # Sq=48：48 % 32 != 0 → masked 路径（尾部 query 块不满）
    set_seed()
    run_case(1, 16, 48, 256, 64, 64, torch.float16, seed=2)


def test_masked_tail_kv():
    # Sv=200：200 % 256 != 0 → masked 路径（尾部 KV 块不满）
    set_seed()
    run_case(1, 8, 64, 200, 64, 64, torch.bfloat16, seed=3)


def test_masked_both_tails_d128():
    set_seed()
    run_case(2, 4, 100, 300, 128, 128, torch.bfloat16, seed=4)


def test_small_short_seq_masked():
    # Sq=16/Sv=16 < 默认 tile → 纯 masked 边界（每块都填 pad）
    set_seed()
    run_case(1, 4, 16, 16, 64, 64, torch.float16, seed=5)


def test_non_standard_dv_fp32_dot():
    # D_v=32 不在 tiles 表 → 950PR 自动走 fp32 dot 高精度路径（910B3 显式兜底也覆盖）
    set_seed()
    run_case(1, 4, 64, 64, 64, 32, torch.float16, seed=6)


def test_explicit_exact_tile_override():
    # 显式 exact_tile=True/False：整除 shape 强制切换两条内核，验证输出一致
    set_seed()
    q, k, v, tq, tk, tv = make_case(1, 8, 128, 256, 64, 64, torch.float16, seed=7)
    sm_scale = 64 ** (-0.5)
    o_m, to_m = flash_attn_jvp_fwd(
        q, k, v, tq, tk, tv, sm_scale=sm_scale, exact_tile=False
    )
    o_e, to_e = flash_attn_jvp_fwd(
        q, k, v, tq, tk, tv, sm_scale=sm_scale, exact_tile=True
    )
    torch.testing.assert_close(o_m, o_e, atol=ATOL, rtol=RTOL)
    torch.testing.assert_close(to_m, to_e, atol=ATOL, rtol=RTOL)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_param_dtype(dtype):
    set_seed()
    run_case(1, 8, 64, 128, 64, 64, dtype, seed=8)
