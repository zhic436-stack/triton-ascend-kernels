# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights to
# use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
# of the Software, and to permit persons to whom the Software is furnished to do
# so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Triton-Ascend implementation of AddRmsNorm for 2D/3D FP16/BF16 tensors."""

from __future__ import annotations

__all__ = ["add_rms_norm"]

import os

import torch
import triton
import triton.language as tl

os.environ.setdefault("TRITON_ALL_BLOCKS_PARALLEL", "1")


@triton.jit
def _add_rms_norm_row_kernel(
    x1_ptr,
    x2_ptr,
    gamma_ptr,
    y_ptr,
    rstd_ptr,
    xout_ptr,
    h_size: tl.constexpr,
    epsilon: tl.constexpr,
    block_h: tl.constexpr,
):
    row = tl.program_id(axis=0)
    cols = tl.arange(0, block_h)
    offsets = row * h_size + cols

    x1 = tl.load(x1_ptr + offsets).to(tl.float32)
    x2 = tl.load(x2_ptr + offsets).to(tl.float32)
    z = x1 + x2
    variance = tl.sum(z * z, axis=0) / h_size
    rstd = 1.0 / tl.sqrt(variance + epsilon)
    gamma = tl.load(gamma_ptr + cols).to(tl.float32)
    tl.store(rstd_ptr + row, rstd)
    tl.store(y_ptr + offsets, z * rstd * gamma)
    tl.store(xout_ptr + offsets, z)


@triton.jit
def _add_rms_norm_two_seq_kernel(
    x1_ptr,
    x2_ptr,
    gamma_ptr,
    y_ptr,
    rstd_ptr,
    xout_ptr,
    n_rows,
    h_size: tl.constexpr,
    epsilon: tl.constexpr,
    block_h: tl.constexpr,
):
    pair = tl.program_id(axis=0)
    row0 = pair * 2
    row1 = row0 + 1
    row1_valid = row1 < n_rows
    cols = tl.arange(0, block_h)
    gamma = tl.load(gamma_ptr + cols).to(tl.float32)

    offsets0 = row0 * h_size + cols
    x10 = tl.load(x1_ptr + offsets0).to(tl.float32)
    x20 = tl.load(x2_ptr + offsets0).to(tl.float32)
    z0 = x10 + x20
    variance0 = tl.sum(z0 * z0, axis=0) / h_size
    rstd0 = 1.0 / tl.sqrt(variance0 + epsilon)
    y0 = z0 * rstd0 * gamma
    tl.store(rstd_ptr + row0, rstd0)
    tl.store(y_ptr + offsets0, y0)
    tl.store(xout_ptr + offsets0, z0)

    offsets1 = row1 * h_size + cols
    x11 = tl.load(x1_ptr + offsets1, mask=row1_valid, other=0.0).to(tl.float32)
    x21 = tl.load(x2_ptr + offsets1, mask=row1_valid, other=0.0).to(tl.float32)
    z1 = x11 + x21
    variance1 = tl.sum(z1 * z1, axis=0) / h_size
    rstd1 = 1.0 / tl.sqrt(variance1 + epsilon)
    y1 = z1 * rstd1 * gamma
    tl.store(rstd_ptr + row1, rstd1, mask=row1_valid)
    tl.store(y_ptr + offsets1, y1, mask=row1_valid)
    tl.store(xout_ptr + offsets1, z1, mask=row1_valid)


@triton.jit
def _add_rms_norm_partial_sum_kernel(
    x1_ptr,
    x2_ptr,
    partial_ptr,
    h_size: tl.constexpr,
    n_chunks: tl.constexpr,
    block_h: tl.constexpr,
):
    row = tl.program_id(axis=0)
    chunk = tl.program_id(axis=1)
    cols = tl.arange(0, block_h)
    hidden = chunk * block_h + cols
    mask = hidden < h_size
    offsets = row * h_size + hidden

    x1 = tl.load(x1_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(x2_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    z = x1 + x2
    sq = tl.where(mask, z * z, 0.0)
    partial = tl.sum(sq, axis=0)
    tl.store(partial_ptr + row * n_chunks + chunk, partial)


@triton.jit
def _add_rms_norm_reduce_rstd_kernel(
    partial_ptr,
    rstd_ptr,
    n_chunks: tl.constexpr,
    h_size: tl.constexpr,
    epsilon: tl.constexpr,
    block_chunks: tl.constexpr,
):
    row = tl.program_id(axis=0)
    chunks = tl.arange(0, block_chunks)
    mask = chunks < n_chunks
    partial = tl.load(partial_ptr + row * n_chunks + chunks, mask=mask, other=0.0).to(
        tl.float32
    )
    total = tl.sum(partial, axis=0)
    variance = total / h_size
    tl.store(rstd_ptr + row, 1.0 / tl.sqrt(variance + epsilon))


@triton.jit
def _add_rms_norm_apply_chunk_kernel(
    x1_ptr,
    x2_ptr,
    gamma_ptr,
    rstd_ptr,
    y_ptr,
    xout_ptr,
    h_size: tl.constexpr,
    block_h: tl.constexpr,
):
    row = tl.program_id(axis=0)
    chunk = tl.program_id(axis=1)
    cols = tl.arange(0, block_h)
    hidden = chunk * block_h + cols
    mask = hidden < h_size
    offsets = row * h_size + hidden

    x1 = tl.load(x1_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(x2_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    z = x1 + x2
    gamma = tl.load(gamma_ptr + hidden, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row).to(tl.float32)
    y = z * rstd * gamma
    tl.store(y_ptr + offsets, y, mask=mask)
    tl.store(xout_ptr + offsets, z, mask=mask)


_SUPPORTED_FLOAT_DTYPES = (torch.float16, torch.bfloat16)


def _require_contiguous_npu(name: str, tensor: torch.Tensor) -> None:
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if tensor.device.type != "npu":
        raise ValueError(f"{name} must be an NPU tensor, got device {tensor.device}")


def _validate_matching_data_tensor(
    name: str,
    tensor: torch.Tensor,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    if tensor.dtype != dtype:
        raise TypeError(f"{name} dtype mismatch: expected {dtype}, got {tensor.dtype}")
    if tuple(tensor.shape) != shape:
        raise ValueError(
            f"{name} shape mismatch: expected {shape}, got {tuple(tensor.shape)}"
        )
    _require_contiguous_npu(name, tensor)
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got device {tensor.device}")


def _validate_gamma(
    gamma: torch.Tensor,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    if gamma.dtype != dtype:
        raise TypeError(f"gamma dtype mismatch: expected {dtype}, got {gamma.dtype}")
    h_size = int(shape[-1])
    expected_shape = (h_size,)
    if tuple(gamma.shape) != expected_shape:
        raise ValueError(
            f"gamma shape mismatch: expected {expected_shape}, got {tuple(gamma.shape)}"
        )
    if not gamma.is_contiguous():
        raise ValueError("gamma must be contiguous")
    if gamma.device != device:
        raise ValueError(f"gamma must be on {device}, got device {gamma.device}")


@torch.inference_mode()
def add_rms_norm(
    x1: torch.Tensor,
    x2: torch.Tensor,
    gamma: torch.Tensor,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute AddRmsNorm and return ``(y, rstd, xout)``.

    Inputs are contiguous FP16/BF16 NPU tensors with shape ``[M, H]`` or
    ``[B, S, H]``. ``gamma`` must have shape ``[H]`` and each logical row is
    normalized independently over its final dimension.
    """

    shape = tuple(x1.shape)
    if x1.dim() not in (2, 3):
        raise ValueError(
            f"x1 must be rank-2 [M, H] or rank-3 [B, S, H], got rank {x1.dim()}"
        )
    if x1.dtype not in _SUPPORTED_FLOAT_DTYPES:
        raise TypeError(
            f"AddRmsNorm supports float16 and bfloat16 inputs, got {x1.dtype}"
        )
    _require_contiguous_npu("x1", x1)
    _validate_matching_data_tensor("x2", x2, shape, x1.dtype, x1.device)

    epsilon_value = float(epsilon)
    if epsilon_value <= 0.0:
        raise ValueError("epsilon must be positive")

    h_size = int(shape[-1])
    if h_size <= 0:
        raise ValueError("H must be positive")
    _validate_gamma(gamma, shape, x1.dtype, x1.device)

    n_rows = int(x1.numel() // h_size)
    y = torch.empty_like(x1)
    xout = torch.empty_like(x1)
    rstd = torch.empty((n_rows,), device=x1.device, dtype=torch.float32)
    block_h = h_size
    grid = (n_rows,)
    if h_size <= 8192:
        use_two_rows = n_rows >= 64 or (n_rows >= 32 and h_size < 8192)
        if use_two_rows:
            _add_rms_norm_two_seq_kernel[((n_rows + 1) // 2,)](
                x1,
                x2,
                gamma,
                y,
                rstd,
                xout,
                n_rows,
                h_size,
                epsilon_value,
                block_h,
            )
        else:
            _add_rms_norm_row_kernel[grid](
                x1,
                x2,
                gamma,
                y,
                rstd,
                xout,
                h_size,
                epsilon_value,
                block_h,
            )
    else:
        chunk_h = 8192
        n_chunks = (h_size + chunk_h - 1) // chunk_h
        block_chunks = int(triton.next_power_of_2(n_chunks))
        if block_chunks > 8192:
            raise ValueError(
                f"chunk count block={block_chunks} exceeds this Triton-Ascend implementation limit"
            )
        partial = torch.empty((n_rows, n_chunks), device=x1.device, dtype=torch.float32)
        chunk_grid = (n_rows, n_chunks)
        _add_rms_norm_partial_sum_kernel[chunk_grid](
            x1,
            x2,
            partial,
            h_size,
            n_chunks,
            chunk_h,
        )
        _add_rms_norm_reduce_rstd_kernel[grid](
            partial,
            rstd,
            n_chunks,
            h_size,
            epsilon_value,
            block_chunks,
        )
        _add_rms_norm_apply_chunk_kernel[chunk_grid](
            x1,
            x2,
            gamma,
            rstd,
            y,
            xout,
            h_size,
            chunk_h,
        )
    return y, rstd.reshape(shape[:-1] + (1,)), xout
