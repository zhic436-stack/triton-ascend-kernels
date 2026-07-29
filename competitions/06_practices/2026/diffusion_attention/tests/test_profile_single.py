# -*- coding: utf-8 -*-
"""
diffusion_attention 单场景性能 profiling 脚本，由 sample.sh 调用。
用法: python test_profile_single.py <scenario> <backend> <shape>
  scenario: non-gqa | gqa
  backend:  triton | npu
  shape:    (B,N,S,H) 格式，如 (1,4,64,64)
"""

import sys
import os

# 修复系统 sqlite3 模块损坏问题（torch_npu 依赖）
import pysqlite3

import torch
import torch_npu

sys.modules["sqlite3"] = pysqlite3

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from test_common import create_attention_inputs, get_device
from src.diffusion_attention import (
    diffusion_attention_fwd as triton_diffusion_attention_fwd,
)


def npu_fusion_attention_fwd(query, key, value, scale, enable_gqa):
    """通过 torch_npu.npu_fusion_attention 调用 NPU 原生 Flash Attention。"""
    S = query.shape[2]
    head_num = query.shape[1]
    npu_mask = torch.zeros(S, S, dtype=torch.bool, device=query.device)  # 全 False = 全参与
    result = torch_npu.npu_fusion_attention(
        query,
        key,
        value,
        head_num=head_num,
        input_layout="BNSD",
        scale=scale,
        atten_mask=npu_mask,
        sparse_mode=1,
    )
    return result[0]


def main():
    if len(sys.argv) != 4:
        print(f"Usage: {sys.argv[0]} <scenario> <backend> <shape>")
        print("  scenario: non-gqa | gqa")
        print("  backend:  triton | npu")
        print("  shape:    (B,N,S,H) format, e.g., (1,4,64,64)")
        sys.exit(1)

    scenario = sys.argv[1]
    backend = sys.argv[2]
    shape_str = sys.argv[3]

    if scenario not in ("non-gqa", "gqa"):
        print(f"Unknown scenario: {scenario}, must be 'non-gqa' or 'gqa'")
        sys.exit(1)

    if backend not in ("triton", "npu"):
        print(f"Unknown backend: {backend}, must be 'triton' or 'npu'")
        sys.exit(1)

    # 解析 shape 参数: (B,N,S,H)
    try:
        shape_str = shape_str.strip("()")
        B, N, S, H = map(int, shape_str.split(","))
    except Exception as e:
        print(f"Invalid shape format: {shape_str}, expected (B,N,S,H)")
        print(f"Error: {e}")
        sys.exit(1)

    enable_gqa = scenario == "gqa"
    device = get_device()
    scale = 1.0 / (H**0.5)

    # 构建输入（使用全参与 mask）
    query, key, value, _ = create_attention_inputs(
        B, N, S, H, device=device, enable_gqa=enable_gqa, mask_type="full"
    )

    # 选择算子
    if backend == "triton":
        op_fn = lambda: triton_diffusion_attention_fwd(
            query,
            key,
            value,
            mask=torch.ones(S, S, dtype=torch.bool, device=device),
            scale=scale,
            enable_gqa=enable_gqa,
        )
    else:
        op_fn = lambda: npu_fusion_attention_fwd(
            query, key, value, scale=scale, enable_gqa=enable_gqa
        )

    # 运行 1 次算子（预热和计时由 sample.sh 控制）
    torch.npu.synchronize()
    _ = op_fn()
    torch.npu.synchronize()

    print(
        f"[test_profile_single] scenario={scenario}, backend={backend}, "
        f"shape=({B},{N},{S},{H}), enable_gqa={enable_gqa}"
    )


if __name__ == "__main__":
    main()
