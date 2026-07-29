# -*- coding: utf-8 -*-
"""
Diffusion Attention 前向算子精度测试。

对比自研 Triton 实现与 torch_npu.npu_fusion_attention 的精度。

运行方法:
    pytest test_accuracy_diffusion_attention.py -v
    pytest test_accuracy_diffusion_attention.py -v -k "test_triton_vs_npu_basic"
    pytest test_accuracy_diffusion_attention.py -v --tb=short
"""

import os
import sys

import pysqlite3

import pytest
import torch
import torch_npu

sys.modules["sqlite3"] = pysqlite3

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from test_common import create_attention_inputs, get_device
from src.diffusion_attention import (
    diffusion_attention_fwd as triton_diffusion_attention_fwd,
)


# ============================================================================
# npu_fusion_attention 参考实现
# ============================================================================


def npu_fusion_attention_ref(query, key, value, mask, scale, enable_gqa):
    """调用 torch_npu.npu_fusion_attention 作为参考实现。
    npu mask 语义: True=被屏蔽（与自研相反，自研 True=保留）。
    返回 (output, lse) 与自研接口对齐。
    """
    B, N, S, H = query.shape

    # npu mask: True=屏蔽, False=参与
    npu_mask = ~mask.to(torch.bool)

    if enable_gqa:
        # GQA: 通过 head_num 参数自动处理
        head_num = N
    else:
        head_num = N

    result = torch_npu.npu_fusion_attention(
        query,
        key,
        value,
        head_num=head_num,
        input_layout="BNSD",
        scale=scale,
        atten_mask=npu_mask,
        sparse_mode=1,  # allMask
    )

    output = result[0]
    softmax_max = result[1][:, :, :, 0]  # [B,N,S]
    softmax_sum = result[2][:, :, :, 0]  # [B,N,S]
    lse = torch.log(softmax_sum) + softmax_max
    return output, lse


# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def device():
    return get_device()


@pytest.fixture(
    params=[
        (1, 4, 64, 64),
        (4, 16, 512, 64),
        (4, 32, 1024, 128),
    ]
)
def shape(request):
    return request.param


@pytest.fixture(params=["full", "causal", "random"])
def mask_type(request):
    return request.param


@pytest.fixture(
    params=[
        (False, None),
        (True, 4),
    ]
)
def gqa_config(request):
    return request.param


# ============================================================================
# 工具函数
# ============================================================================


def compare_outputs(triton_out, npu_out, triton_lse, npu_lse):
    """比较自研 Triton 与 npu_fusion_attention 的精度。

    精度要求：
    - output (float32): rtol=1e-2, atol=1e-2
    - lse (float32): rtol=1e-5, atol=1e-5
    """
    error_msg = ""

    if triton_out.shape != npu_out.shape:
        error_msg += f"output 形状不一致: triton {triton_out.shape} vs npu {npu_out.shape}\n"
        return False, False, error_msg

    if triton_out.dtype != npu_out.dtype:
        error_msg += f"output 类型不一致: triton {triton_out.dtype} vs npu {npu_out.dtype}\n"
        return False, False, error_msg

    if triton_lse.shape != npu_lse.shape:
        error_msg += f"lse 形状不一致: triton {triton_lse.shape} vs npu {npu_lse.shape}\n"
        return False, False, error_msg

    # output: FP32 比较
    fp32_rtol, fp32_atol = 1e-2, 1e-2
    out_match = torch.allclose(triton_out, npu_out, rtol=fp32_rtol, atol=fp32_atol)
    if not out_match:
        max_diff = (triton_out - npu_out).abs().max().item()
        error_msg += (
            f"output 不匹配 (rtol={fp32_rtol}, atol={fp32_atol}): max_diff={max_diff}\n"
        )

    # lse: FP32 比较
    fp32_rtol, fp32_atol = 1e-5, 1e-5
    lse_match = torch.allclose(triton_lse, npu_lse, rtol=fp32_rtol, atol=fp32_atol)
    if not lse_match:
        max_diff = (triton_lse - npu_lse).abs().max().item()
        error_msg += (
            f"lse 不匹配 (rtol={fp32_rtol}, atol={fp32_atol}): max_diff={max_diff}\n"
        )

    return out_match, lse_match, error_msg


# ============================================================================
# 测试用例: 自研 Triton vs npu_fusion_attention
# ============================================================================


class TestTritonVsNpu:
    """对比自研 Triton 与 npu_fusion_attention 的精度"""

    def test_triton_vs_npu_basic(self, device, shape):
        B, N, S, H = shape
        query, key, value, mask = create_attention_inputs(
            B, N, S, H, device=device, mask_type="full"
        )
        scale = 1.0 / (H**0.5)

        npu_out, npu_lse = npu_fusion_attention_ref(
            query, key, value, mask, scale, enable_gqa=False
        )
        triton_out, triton_lse = triton_diffusion_attention_fwd(
            query, key, value, mask=mask, scale=scale, enable_gqa=False
        )

        out_match, lse_match, error_msg = compare_outputs(
            triton_out, npu_out, triton_lse, npu_lse
        )
        assert out_match, f"output: {error_msg}"
        assert lse_match, f"lse: {error_msg}"

    def test_triton_vs_npu_gqa(self, device, gqa_config):
        enable_gqa, N_kv = gqa_config
        B, N, S, H = 1, 16, 256, 64
        query, key, value, mask = create_attention_inputs(
            B,
            N,
            S,
            H,
            device=device,
            enable_gqa=enable_gqa,
            N_kv=N_kv,
            mask_type="full",
        )
        scale = 1.0 / (H**0.5)

        npu_out, npu_lse = npu_fusion_attention_ref(
            query, key, value, mask, scale, enable_gqa=enable_gqa
        )
        triton_out, triton_lse = triton_diffusion_attention_fwd(
            query, key, value, mask=mask, scale=scale, enable_gqa=enable_gqa
        )

        out_match, lse_match, error_msg = compare_outputs(
            triton_out, npu_out, triton_lse, npu_lse
        )
        assert out_match, f"output: {error_msg}"
        assert lse_match, f"lse: {error_msg}"

    def test_triton_vs_npu_masks(self, device, mask_type):
        B, N, S, H = 1, 4, 256, 64
        query, key, value, mask = create_attention_inputs(
            B, N, S, H, device=device, mask_type=mask_type
        )
        scale = 1.0 / (H**0.5)

        npu_out, npu_lse = npu_fusion_attention_ref(
            query, key, value, mask, scale, enable_gqa=False
        )
        triton_out, triton_lse = triton_diffusion_attention_fwd(
            query, key, value, mask=mask, scale=scale, enable_gqa=False
        )

        out_match, lse_match, error_msg = compare_outputs(
            triton_out, npu_out, triton_lse, npu_lse
        )
        assert out_match, f"output: {error_msg}"
        assert lse_match, f"lse: {error_msg}"
