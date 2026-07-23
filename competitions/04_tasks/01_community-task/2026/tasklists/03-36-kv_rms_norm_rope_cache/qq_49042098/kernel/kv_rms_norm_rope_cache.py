# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Triton-Ascend implementation for KvRmsNormRopeCache."""

from __future__ import annotations

__all__ = ["kv_rms_norm_rope_cache"]

from typing import Tuple

import torch
import torch_npu
import triton
import triton.language as tl
import triton.language.extra.cann.extension as extension


_VECTOR_CORE_COUNTS: dict[int, int] = {}


def _vector_core_count(device_index: int) -> int:
    cached = _VECTOR_CORE_COUNTS.get(device_index)
    if cached is not None:
        return cached
    limits = torch_npu.npu.npu_config.get_device_limit(device_index)
    count = int(limits.get("vector_core_num", 0))
    if count <= 0:
        raise RuntimeError(
            f"invalid vector core count for npu:{device_index}: {limits}"
        )
    _VECTOR_CORE_COUNTS[device_index] = count
    return count


@triton.jit
def _update_inplace_kernel(
    kv,
    gamma,
    cos,
    sin,
    index,
    k_cache,
    ckv_cache,
    bsz: tl.constexpr,
    skv: tl.constexpr,
    scache: tl.constexpr,
    epsilon: tl.constexpr,
    BLOCK_VALUE: tl.constexpr,
    ROWS_PER_PROGRAM: tl.constexpr,
    HAS_TAIL: tl.constexpr,
    COALESCE_ROPE_PAIR: tl.constexpr,
    MERGE_K_STORE: tl.constexpr,
):
    pid = tl.program_id(0)

    value_lane = tl.arange(0, BLOCK_VALUE)
    rope_lane = tl.arange(0, 32)
    k_lane = tl.arange(0, 64)
    if MERGE_K_STORE:
        k_zero = tl.zeros((64,), dtype=tl.float32)
    gamma_v = tl.load(gamma + value_lane).to(tl.float32)
    for row_slot in tl.static_range(0, ROWS_PER_PROGRAM):
        b = pid * ROWS_PER_PROGRAM + row_slot
        if HAS_TAIL:
            row_valid = b < bsz
            safe_b = tl.minimum(b, tl.maximum(bsz - 1, 0))
        else:
            row_valid = True
            safe_b = b

        for ss in range(0, skv):
            idx = tl.load(index + safe_b * skv + ss)
            if not MERGE_K_STORE:
                valid = row_valid & (idx >= 0) & (idx < scache)
            kv_base = (safe_b * skv + ss) * 576
            k_cache_base = (safe_b * scache + idx) * 64
            if not MERGE_K_STORE:
                ckv_cache_base = (safe_b * scache + idx) * 512

            value = tl.load(kv + kv_base + value_lane).to(tl.float32)
            if COALESCE_ROPE_PAIR:
                rope_raw = tl.load(kv + kv_base + 512 + k_lane).to(tl.float32)
                rope_even, rope_odd = tl.split(tl.reshape(rope_raw, (32, 2)))
            else:
                rope_even = tl.load(kv + kv_base + 512 + 2 * rope_lane).to(tl.float32)
                rope_odd = tl.load(kv + kv_base + 513 + 2 * rope_lane).to(tl.float32)

            cos_lo = tl.load(cos + safe_b * 64 + rope_lane).to(tl.float32)
            cos_hi = tl.load(cos + safe_b * 64 + 32 + rope_lane).to(tl.float32)
            sin_lo = tl.load(sin + safe_b * 64 + rope_lane).to(tl.float32)
            sin_hi = tl.load(sin + safe_b * 64 + 32 + rope_lane).to(tl.float32)

            k_lo = rope_even * cos_lo - rope_odd * sin_lo
            k_hi = rope_odd * cos_hi + rope_even * sin_hi
            if MERGE_K_STORE:
                k_out = extension.insert_slice(
                    k_zero, k_lo, offsets=(0,), sizes=(32,), strides=(1,)
                )
                k_out = extension.insert_slice(
                    k_out, k_hi, offsets=(32,), sizes=(32,), strides=(1,)
                )

            if not MERGE_K_STORE:
                if valid:
                    tl.store(k_cache + k_cache_base + rope_lane, k_lo)
                    tl.store(k_cache + k_cache_base + 32 + rope_lane, k_hi)

            variance = tl.sum(value * value, axis=0) / 512.0
            ckv_val = value * tl.rsqrt(variance + epsilon) * gamma_v
            if MERGE_K_STORE:
                valid = row_valid & (idx >= 0) & (idx < scache)
                if valid:
                    tl.store(k_cache + k_cache_base + k_lane, k_out)
                    ckv_cache_base = (safe_b * scache + idx) * 512
                    tl.store(ckv_cache + ckv_cache_base + value_lane, ckv_val)
            else:
                if valid:
                    tl.store(ckv_cache + ckv_cache_base + value_lane, ckv_val)


@triton.jit
def _update_high_grid_pair_kernel(
    kv,
    gamma,
    cos,
    sin,
    index,
    k_cache,
    ckv_cache,
    scache: tl.constexpr,
    epsilon: tl.constexpr,
    BLOCK_VALUE: tl.constexpr,
):
    pid = tl.program_id(0)
    b0 = pid * 2
    b1 = b0 + 1

    value_lane = tl.arange(0, BLOCK_VALUE)
    rope_lane = tl.arange(0, 32)
    k_lane = tl.arange(0, 64)
    gamma_v = tl.load(gamma + value_lane).to(tl.float32)

    idx0 = tl.load(index + b0)
    idx1 = tl.load(index + b1)
    valid0 = (idx0 >= 0) & (idx0 < scache)
    valid1 = (idx1 >= 0) & (idx1 < scache)

    kv_base0 = b0 * 576
    kv_base1 = b1 * 576
    k_cache_base0 = (b0 * scache + idx0) * 64
    k_cache_base1 = (b1 * scache + idx1) * 64
    ckv_cache_base0 = (b0 * scache + idx0) * 512
    ckv_cache_base1 = (b1 * scache + idx1) * 512

    value0 = tl.load(kv + kv_base0 + value_lane).to(tl.float32)
    value1 = tl.load(kv + kv_base1 + value_lane).to(tl.float32)
    rope_raw0 = tl.load(kv + kv_base0 + 512 + k_lane).to(tl.float32)
    rope_raw1 = tl.load(kv + kv_base1 + 512 + k_lane).to(tl.float32)
    rope_even0, rope_odd0 = tl.split(tl.reshape(rope_raw0, (32, 2)))
    rope_even1, rope_odd1 = tl.split(tl.reshape(rope_raw1, (32, 2)))

    cos_lo0 = tl.load(cos + b0 * 64 + rope_lane).to(tl.float32)
    cos_hi0 = tl.load(cos + b0 * 64 + 32 + rope_lane).to(tl.float32)
    sin_lo0 = tl.load(sin + b0 * 64 + rope_lane).to(tl.float32)
    sin_hi0 = tl.load(sin + b0 * 64 + 32 + rope_lane).to(tl.float32)
    cos_lo1 = tl.load(cos + b1 * 64 + rope_lane).to(tl.float32)
    cos_hi1 = tl.load(cos + b1 * 64 + 32 + rope_lane).to(tl.float32)
    sin_lo1 = tl.load(sin + b1 * 64 + rope_lane).to(tl.float32)
    sin_hi1 = tl.load(sin + b1 * 64 + 32 + rope_lane).to(tl.float32)

    k_lo0 = rope_even0 * cos_lo0 - rope_odd0 * sin_lo0
    k_hi0 = rope_odd0 * cos_hi0 + rope_even0 * sin_hi0
    k_lo1 = rope_even1 * cos_lo1 - rope_odd1 * sin_lo1
    k_hi1 = rope_odd1 * cos_hi1 + rope_even1 * sin_hi1

    if valid0:
        tl.store(k_cache + k_cache_base0 + rope_lane, k_lo0)
        tl.store(k_cache + k_cache_base0 + 32 + rope_lane, k_hi0)
    variance0 = tl.sum(value0 * value0, axis=0) / 512.0

    if valid1:
        tl.store(k_cache + k_cache_base1 + rope_lane, k_lo1)
        tl.store(k_cache + k_cache_base1 + 32 + rope_lane, k_hi1)
    variance1 = tl.sum(value1 * value1, axis=0) / 512.0

    ckv_val0 = value0 * tl.rsqrt(variance0 + epsilon) * gamma_v
    ckv_val1 = value1 * tl.rsqrt(variance1 + epsilon) * gamma_v
    if valid0:
        tl.store(ckv_cache + ckv_cache_base0 + value_lane, ckv_val0)
    if valid1:
        tl.store(ckv_cache + ckv_cache_base1 + value_lane, ckv_val1)


def _check_tensor_contract(
    kv: torch.Tensor,
    gamma: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    index: torch.Tensor,
    k_cache: torch.Tensor,
    ckv_cache: torch.Tensor,
) -> int:
    device_index: int | None = None
    for name, tensor, expected_dtype in (
        ("kv", kv, torch.bfloat16),
        ("gamma", gamma, torch.bfloat16),
        ("cos", cos, torch.bfloat16),
        ("sin", sin, torch.bfloat16),
        ("index", index, torch.int64),
        ("kCacheRef", k_cache, torch.bfloat16),
        ("ckvCacheRef", ckv_cache, torch.bfloat16),
    ):
        if tensor.dtype != expected_dtype:
            raise TypeError(f"{name} must be {expected_dtype}, got {tensor.dtype}")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        if tensor.device.type != "npu" or tensor.device.index is None:
            raise ValueError(f"{name} must be on an initialized NPU device")
        current_index = int(tensor.device.index)
        if device_index is None:
            device_index = current_index
        elif current_index != device_index:
            raise ValueError("all tensors must be on the same NPU device")
    if device_index is None:
        raise RuntimeError("no NPU device was resolved")
    return device_index


def _resolve_shape_contract(
    kv: torch.Tensor,
    gamma: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    index: torch.Tensor,
    k_cache: torch.Tensor,
    ckv_cache: torch.Tensor,
) -> tuple[int, int, int]:
    if kv.dim() != 4:
        raise ValueError("kv must have shape [B, 1, Skv, 576]")
    bsz, heads, skv, total_dim = [int(v) for v in kv.shape]
    has_invalid_extent = bsz <= 0 or skv <= 0
    has_invalid_layout = heads != 1 or total_dim != 576
    if has_invalid_extent or has_invalid_layout:
        raise ValueError("kv must have positive B/Skv and shape [B, 1, Skv, 576]")
    if tuple(gamma.shape) != (512,):
        raise ValueError("gamma must have shape [512]")
    if tuple(cos.shape) != (bsz, 1, 1, 64) or tuple(sin.shape) != tuple(cos.shape):
        raise ValueError("cos and sin must have shape [B, 1, 1, 64]")
    if tuple(index.shape) != (bsz, skv):
        raise ValueError("index must have shape [B, Skv]")
    if k_cache.dim() != 4 or ckv_cache.dim() != 4:
        raise ValueError("cache tensors must be rank-4")
    if int(k_cache.shape[0]) < bsz or int(ckv_cache.shape[0]) < bsz:
        raise ValueError("cache batch dimensions must be at least B")
    if int(k_cache.shape[1]) != 1 or int(ckv_cache.shape[1]) != 1:
        raise ValueError("cache head dimensions must be N=1")
    scache = int(k_cache.shape[2])
    if scache <= 0 or int(ckv_cache.shape[2]) != scache:
        raise ValueError("cache tensors must have the same positive Scache")
    if int(k_cache.shape[3]) != 64 or int(ckv_cache.shape[3]) != 512:
        raise ValueError("cache tensors must end in Dk=64 and Dv=512")
    return bsz, skv, scache


def kv_rms_norm_rope_cache(
    kv: torch.Tensor,
    gamma: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    index: torch.Tensor,
    kCacheRef: torch.Tensor,
    ckvCacheRef: torch.Tensor,
    epsilon: float = 1.0e-5,
    cache_mode: str = "Norm",
) -> Tuple[torch.Tensor, torch.Tensor]:
    if str(cache_mode) != "Norm":
        raise ValueError('kv_rms_norm_rope_cache supports only cache_mode="Norm"')
    if float(epsilon) <= 0.0:
        raise ValueError("epsilon must be positive")
    device_index = _check_tensor_contract(
        kv, gamma, cos, sin, index, kCacheRef, ckvCacheRef
    )
    bsz, skv, scache = _resolve_shape_contract(
        kv, gamma, cos, sin, index, kCacheRef, ckvCacheRef
    )

    vector_cores = _vector_core_count(device_index)
    rows_per_program = max(1, (bsz + vector_cores - 1) // vector_cores)
    if skv == 1 and rows_per_program == 1 and bsz > vector_cores // 2:
        rows_per_program = 2
    grid_size = (bsz + rows_per_program - 1) // rows_per_program
    has_tail = grid_size * rows_per_program != bsz
    use_high_grid_pair = (
        skv == 1
        and rows_per_program == 2
        and not has_tail
        and grid_size > vector_cores // 2
    )
    if use_high_grid_pair:
        _update_high_grid_pair_kernel[(grid_size,)](
            kv,
            gamma,
            cos,
            sin,
            index,
            kCacheRef,
            ckvCacheRef,
            scache,
            float(epsilon),
            BLOCK_VALUE=512,
        )
    else:
        _update_inplace_kernel[(grid_size,)](
            kv,
            gamma,
            cos,
            sin,
            index,
            kCacheRef,
            ckvCacheRef,
            bsz,
            skv,
            scache,
            float(epsilon),
            BLOCK_VALUE=512,
            ROWS_PER_PROGRAM=rows_per_program,
            HAS_TAIL=has_tail,
            COALESCE_ROPE_PAIR=skv == 1,
            MERGE_K_STORE=grid_size <= vector_cores // 2,
        )
    return kCacheRef, ckvCacheRef
