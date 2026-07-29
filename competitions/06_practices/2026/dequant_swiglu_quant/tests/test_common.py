# -*- coding: utf-8 -*-
"""
公共输入生成模块，供精度测试和性能测试共用。
"""

import torch


def get_device():
    """选择设备：优先 NPU，其次 CUDA，最后 CPU"""
    if torch.npu.is_available():
        return torch.device("npu")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")


def create_input_tensors(tokens_num, hidden_size, dtype, device):
    """创建输入张量，hidden_size 需要是偶数（因为 x 的最后一维是 2H）"""
    x_hidden = hidden_size * 2  # x 的最后一维是 2H

    if dtype == torch.int32:
        x = torch.randint(
            -100, 100, (tokens_num, x_hidden), dtype=torch.int32, device=device
        )
        weight_scale = torch.randn((1, x_hidden), dtype=torch.float32, device=device)
        activation_scale = torch.randn(
            (tokens_num, 1), dtype=torch.float32, device=device
        )
        bias = torch.randint(-10, 10, (x_hidden,), dtype=torch.int32, device=device)
    elif dtype == torch.bfloat16:
        x = torch.randn((tokens_num, x_hidden), dtype=torch.bfloat16, device=device)
        weight_scale = None
        activation_scale = None
        bias = None
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")

    return x, weight_scale, activation_scale, bias


def create_quant_scale(
    tokens_num, hidden_size, has_quant_scale, group_num=1, device=None
):
    """创建 quant_scale 张量"""
    if has_quant_scale:
        return torch.randn((group_num, hidden_size), dtype=torch.float32, device=device)
    return None


def create_group_index(tokens_num, has_group_index, device):
    """创建 group_index 张量（count 模式）"""
    if has_group_index:
        return torch.tensor([tokens_num], dtype=torch.int64, device=device)
    return None


def create_quant_offset(hidden_size, has_quant_offset, device):
    """创建 quant_offset 张量（静态量化时需要）"""
    if has_quant_offset:
        return torch.randn((1, hidden_size), dtype=torch.float32, device=device)
    return None


def create_fp8_input_tensors(tokens_num, hidden_size, device):
    """
    创建用于 FP8 输出测试的输入张量（INT32 类型）
    使用较小的输入范围，避免 FP8 溢出

    Args:
        tokens_num: token 数量
        hidden_size: 隐藏层大小
        device: 设备

    Returns:
        tuple: (x, weight_scale, activation_scale, bias)
    """
    x_hidden = hidden_size * 2  # x 的最后一维是 2H

    # 使用较小的输入范围，避免 FP8 溢出
    x = torch.randint(-50, 50, (tokens_num, x_hidden), dtype=torch.int32, device=device)
    weight_scale = torch.randn((1, x_hidden), dtype=torch.float32, device=device) * 0.01
    activation_scale = (
        torch.randn((tokens_num, 1), dtype=torch.float32, device=device) * 0.1
    )
    bias = torch.randint(-5, 5, (x_hidden,), dtype=torch.int32, device=device)

    return x, weight_scale, activation_scale, bias
