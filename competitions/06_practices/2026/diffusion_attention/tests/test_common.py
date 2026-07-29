# -*- coding: utf-8 -*-
"""
Diffusion Attention 公共输入生成模块，供精度测试和性能测试共用。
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


def create_mask(S, mask_type="full", device=None):
    """创建 attention mask
    Args:
        S: 序列长度
        mask_type: 'full'（全True）/ 'causal'（下三角）/ 'random'（随机50%）
        device: 设备
    Returns:
        [S, S] bool 张量
    """
    if mask_type == "full":
        mask = torch.ones((S, S), dtype=torch.bool, device=device)
    elif mask_type == "causal":
        mask = torch.tril(torch.ones((S, S), dtype=torch.bool, device=device))
    elif mask_type == "random":
        mask = torch.rand((S, S), device=device) > 0.5
    else:
        raise ValueError(f"Unsupported mask_type: {mask_type}")
    return mask


def create_attention_inputs(
    B, N, S, H, device, enable_gqa=False, N_kv=None, mask_type="full"
):
    """创建 attention 输入张量
    Args:
        B: batch size
        N: query 头数
        S: 序列长度
        H: 头维度（64 或 128）
        device: 设备
        enable_gqa: 是否启用 GQA
        N_kv: KV 头数（GQA 时使用，默认 N//4）
        mask_type: mask 类型
    Returns:
        (query, key, value, mask)
        query: [B, N, S, H] float32
        key: [B, N_kv, S, H] float32（非GQA时 N_kv=N）
        value: [B, N_kv, S, H] float32
        mask: [S, S] bool
    """
    query = torch.randn((B, N, S, H), dtype=torch.float32, device=device)

    if enable_gqa:
        if N_kv is None:
            N_kv = N // 4
    else:
        N_kv = N

    key = torch.randn((B, N_kv, S, H), dtype=torch.float32, device=device)
    value = torch.randn((B, N_kv, S, H), dtype=torch.float32, device=device)
    mask = create_mask(S, mask_type=mask_type, device=device)

    return query, key, value, mask
