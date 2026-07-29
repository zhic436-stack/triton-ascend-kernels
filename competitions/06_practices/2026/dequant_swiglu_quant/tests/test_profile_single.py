# -*- coding: utf-8 -*-
"""
dequant_swiglu_quant 单场景性能 profiling 脚本，由 sample.sh 调用。
用法: python test_profile_single.py <scenario> <backend>
  scenario: dynamic | static
  backend:  triton | npu
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch
import torch_npu

from test_common import (
    create_input_tensors,
    create_quant_scale,
    create_quant_offset,
    get_device,
)
from src.dequant_swiglu_quant import dequant_swiglu_quant as triton_dequant_swiglu_quant


def main():
    if len(sys.argv) != 4:
        print(f"Usage: {sys.argv[0]} <scenario> <backend> <shape>")
        print("  scenario: dynamic | static")
        print("  backend:  triton | npu")
        print("  shape:    (tokens_num,hidden_size) format, e.g., (1024,1024)")
        sys.exit(1)

    scenario = sys.argv[1]
    backend = sys.argv[2]
    shape_str = sys.argv[3]

    if scenario not in ("dynamic", "static"):
        print(f"Unknown scenario: {scenario}, must be 'dynamic' or 'static'")
        sys.exit(1)

    if backend not in ("triton", "npu"):
        print(f"Unknown backend: {backend}, must be 'triton' or 'npu'")
        sys.exit(1)

    # 解析shape参数
    try:
        # 移除括号，分割逗号
        shape_str = shape_str.strip("()")
        tokens_num, hidden_size = map(int, shape_str.split(","))
    except Exception as e:
        print(f"Invalid shape format: {shape_str}, expected (tokens_num,hidden_size)")
        print(f"Error: {e}")
        sys.exit(1)

    # 参数配置
    dtype = torch.int32
    group_num = 1

    if scenario == "dynamic":
        quant_mode = 1
    else:
        quant_mode = 0

    device = get_device()

    # 构建输入
    x, weight_scale, activation_scale, bias = create_input_tensors(
        tokens_num, hidden_size, dtype, device
    )

    has_quant_scale = True
    quant_scale = create_quant_scale(
        tokens_num, hidden_size, has_quant_scale, group_num=group_num, device=device
    )

    has_quant_offset = quant_mode == 0
    quant_offset = create_quant_offset(hidden_size, has_quant_offset, device=device)

    kwargs = dict(
        weight_scale=weight_scale,
        activation_scale=activation_scale,
        bias=bias,
        quant_scale=quant_scale,
        quant_offset=quant_offset,
        quant_mode=quant_mode,
    )

    # 选择算子
    if backend == "triton":
        op_fn = triton_dequant_swiglu_quant
    else:
        op_fn = lambda x, **kw: torch_npu.npu_dequant_swiglu_quant(x, **kw)

    # 运行1次算子（预热和计时由 sample.sh 控制）
    torch.npu.synchronize()
    _ = op_fn(x, **kwargs)
    torch.npu.synchronize()

    print(
        f"[test_profile_single] scenario={scenario}, backend={backend}, "
        f"tokens_num={tokens_num}, hidden_size={hidden_size}, dtype={dtype}, "
        f"quant_mode={quant_mode}, group_num={group_num}"
    )


if __name__ == "__main__":
    main()
