# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
"""Triton-Ascend DynamicQuant for contiguous 2D/3D FP16/BF16 tensors.

The production entrypoint is :func:`dynamic_quant`.  All quantized values and
scales are produced by the Triton kernels in this file; the implementation does
not call a framework, vendor whole-operator, CPU, or reference fallback.
"""

from __future__ import annotations

__all__ = ["dynamic_quant"]

import os
from typing import Tuple

import torch
import triton
import triton.language as tl
import triton.language.extra.cann.extension as al

os.environ.setdefault("TRITON_ALL_BLOCKS_PARALLEL", "1")

_ROW_STRIDE_MIN_ROWS = 48
_ROW_STRIDE_TARGET_ROWS_PER_PROGRAM = 2
_SUPPORTED_FLOAT_DTYPES = (torch.float16, torch.bfloat16)


@triton.jit
def _store_exact_quantized_tiny_guard(
    out_offsets,
    x,
    scale,
    safe_max,
    inv_scale,
    tiny,
    use_renorm: tl.constexpr,
    q_abs: tl.constexpr,
    q_min: tl.constexpr,
    q_max: tl.constexpr,
):
    if use_renorm:
        renorm = tl.where(tiny, 8192.0, 1.0)
        scaled_x = x.to(tl.float32) * renorm
        scaled_inv = q_abs / (safe_max * renorm)
        q = scaled_x * scaled_inv
        if q_abs == 127.0:
            q_out = al.cast(q, tl.int8, overflow_mode="saturate")
        else:
            q_out = q.to(tl.int8)
        tl.store(out_offsets, q_out)
    else:
        if tiny:
            q = x.to(tl.float32) / scale
            q = tl.minimum(tl.maximum(q, q_min), q_max)
            if q_abs == 127.0:
                q_out = al.cast(q, tl.int8, overflow_mode="saturate")
            else:
                q_out = q.to(tl.int8)
            tl.store(out_offsets, q_out)
        else:
            q = x * inv_scale
            if q_abs == 127.0:
                q_out = al.cast(q, tl.int8, overflow_mode="saturate")
            else:
                q_out = q.to(tl.int8)
            tl.store(out_offsets, q_out)


@triton.jit
def _dynamic_quant_single_row_kernel(
    x_ptr,
    out_ptr,
    scale_ptr,
    hidden: tl.constexpr,
    BLOCK_H: tl.constexpr,
    q_abs: tl.constexpr,
    q_min: tl.constexpr,
    q_max: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_H)
    x = tl.load(x_ptr + offs)
    abs_max = tl.max(tl.abs(x), axis=0).to(tl.float32)
    scale = abs_max * (1.0 / q_abs)
    safe_max = tl.where(abs_max == 0.0, 1.0, abs_max)
    inv_scale = q_abs / safe_max
    tiny = inv_scale == float("inf")
    tl.store(scale_ptr, scale)
    _store_exact_quantized_tiny_guard(
        out_ptr + offs,
        x,
        scale,
        safe_max,
        inv_scale,
        tiny,
        BLOCK_H == 8192,
        q_abs,
        q_min,
        q_max,
    )


@triton.jit
def _dynamic_quant_kernel(
    x_ptr,
    out_ptr,
    scale_ptr,
    rows: tl.constexpr,
    hidden: tl.constexpr,
    BLOCK_H: tl.constexpr,
    q_abs: tl.constexpr,
    q_min: tl.constexpr,
    q_max: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    x = tl.load(x_ptr + row * hidden + offs)
    abs_max = tl.max(tl.abs(x), axis=0).to(tl.float32)
    scale = abs_max * (1.0 / q_abs)
    safe_max = tl.where(abs_max == 0.0, 1.0, abs_max)
    inv_scale = q_abs / safe_max
    tiny = inv_scale == float("inf")
    tl.store(scale_ptr + row, scale)
    _store_exact_quantized_tiny_guard(
        out_ptr + row * hidden + offs,
        x,
        scale,
        safe_max,
        inv_scale,
        tiny,
        BLOCK_H == 8192,
        q_abs,
        q_min,
        q_max,
    )


@triton.jit
def _dynamic_quant_kernel_row_stride(
    x_ptr,
    out_ptr,
    scale_ptr,
    rows,
    hidden: tl.constexpr,
    BLOCK_H: tl.constexpr,
    q_abs: tl.constexpr,
    q_min: tl.constexpr,
    q_max: tl.constexpr,
):
    row_start = tl.program_id(0)
    row_step = tl.num_programs(0)
    offs = tl.arange(0, BLOCK_H)
    for row in tl.range(row_start, rows, row_step, num_stages=1):
        x = tl.load(x_ptr + row * hidden + offs)
        al.multibuffer(x, 2)
        abs_max = tl.max(tl.abs(x), axis=0).to(tl.float32)
        scale = abs_max * (1.0 / q_abs)
        safe_max = tl.where(abs_max == 0.0, 1.0, abs_max)
        inv_scale = q_abs / safe_max
        tiny = inv_scale == float("inf")
        tl.store(scale_ptr + row, scale)
        _store_exact_quantized_tiny_guard(
            out_ptr + row * hidden + offs,
            x,
            scale,
            safe_max,
            inv_scale,
            tiny,
            BLOCK_H == 8192,
            q_abs,
            q_min,
            q_max,
        )


@triton.jit
def _dynamic_quant_kernel_scale_merged_pair(
    x_ptr,
    out_ptr,
    scale_ptr,
    hidden: tl.constexpr,
    BLOCK_H: tl.constexpr,
    q_abs: tl.constexpr,
    q_min: tl.constexpr,
    q_max: tl.constexpr,
):
    row0 = tl.program_id(0) * 2
    row1 = row0 + 1
    offs = tl.arange(0, BLOCK_H)

    x0 = tl.load(x_ptr + row0 * hidden + offs)
    max0 = tl.max(tl.abs(x0), axis=0).to(tl.float32)
    scale0 = max0 * (1.0 / q_abs)
    safe0 = tl.where(max0 == 0.0, 1.0, max0)
    inv0 = q_abs / safe0
    tiny0 = inv0 == float("inf")
    _store_exact_quantized_tiny_guard(
        out_ptr + row0 * hidden + offs,
        x0,
        scale0,
        safe0,
        inv0,
        tiny0,
        False,
        q_abs,
        q_min,
        q_max,
    )

    x1 = tl.load(x_ptr + row1 * hidden + offs)
    max1 = tl.max(tl.abs(x1), axis=0).to(tl.float32)
    scale1 = max1 * (1.0 / q_abs)
    safe1 = tl.where(max1 == 0.0, 1.0, max1)
    inv1 = q_abs / safe1
    tiny1 = inv1 == float("inf")
    _store_exact_quantized_tiny_guard(
        out_ptr + row1 * hidden + offs,
        x1,
        scale1,
        safe1,
        inv1,
        tiny1,
        False,
        q_abs,
        q_min,
        q_max,
    )

    scale_pair = tl.join(scale0, scale1)
    scale_offs = tl.arange(0, 2)
    tl.store(scale_ptr + row0 + scale_offs, scale_pair)


@triton.jit
def _dynamic_quant_kernel_row_stride_keepdims(
    x_ptr,
    out_ptr,
    scale_ptr,
    rows,
    hidden: tl.constexpr,
    BLOCK_H: tl.constexpr,
    q_abs: tl.constexpr,
    q_min: tl.constexpr,
    q_max: tl.constexpr,
):
    row_start = tl.program_id(0)
    row_step = tl.num_programs(0)
    offs = tl.arange(0, BLOCK_H)
    scale_offs = tl.arange(0, 1)
    for row in tl.range(row_start, rows, row_step, num_stages=1):
        x = tl.load(x_ptr + row * hidden + offs)
        abs_max = tl.max(tl.abs(x), axis=0, keep_dims=True).to(tl.float32)
        scale = abs_max * (1.0 / q_abs)
        safe_max = tl.where(abs_max == 0.0, 1.0, abs_max)
        inv_scale = q_abs / safe_max
        tiny = tl.max(inv_scale, axis=0) == float("inf")
        tl.store(scale_ptr + row + scale_offs, scale)
        _store_exact_quantized_tiny_guard(
            out_ptr + row * hidden + offs,
            x,
            scale,
            safe_max,
            inv_scale,
            tiny,
            BLOCK_H == 8192,
            q_abs,
            q_min,
            q_max,
        )


@triton.jit
def _dynamic_quant_loop_kernel(
    x_ptr,
    out_ptr,
    scale_ptr,
    hidden: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
    q_abs: tl.constexpr,
    q_min: tl.constexpr,
    q_max: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    abs_max = tl.full((), 0.0, dtype=tl.float32)
    for chunk in range(0, NUM_CHUNKS):
        h = chunk * BLOCK_H + offs
        mask = h < hidden
        x = tl.load(x_ptr + row * hidden + h, mask=mask, other=0.0).to(tl.float32)
        chunk_abs = tl.max(tl.where(mask, tl.abs(x), 0.0), axis=0)
        abs_max = tl.maximum(abs_max, chunk_abs)
    scale = abs_max / q_abs
    safe_max = tl.where(abs_max == 0.0, 1.0, abs_max)
    inv_scale = q_abs / safe_max
    tiny = inv_scale == float("inf")
    tl.store(scale_ptr + row, scale)
    if tiny:
        for chunk in range(0, NUM_CHUNKS):
            h = chunk * BLOCK_H + offs
            mask = h < hidden
            x = tl.load(x_ptr + row * hidden + h, mask=mask, other=0.0).to(tl.float32)
            q = x / scale
            q = tl.minimum(tl.maximum(q, q_min), q_max)
            tl.store(out_ptr + row * hidden + h, q.to(tl.int8), mask=mask)
    else:
        for chunk in range(0, NUM_CHUNKS):
            h = chunk * BLOCK_H + offs
            mask = h < hidden
            x = tl.load(x_ptr + row * hidden + h, mask=mask, other=0.0).to(tl.float32)
            q = x * inv_scale
            tl.store(out_ptr + row * hidden + h, q.to(tl.int8), mask=mask)


@triton.jit
def _dynamic_quant_loop_nomask_kernel(
    x_ptr,
    out_ptr,
    scale_ptr,
    hidden: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
    q_abs: tl.constexpr,
    q_min: tl.constexpr,
    q_max: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    abs_max = tl.full((), 0.0, dtype=tl.float32)
    for chunk in range(0, NUM_CHUNKS):
        h = chunk * BLOCK_H + offs
        x = tl.load(x_ptr + row * hidden + h)
        al.multibuffer(x, 2)
        chunk_abs = tl.max(tl.abs(x), axis=0).to(tl.float32)
        abs_max = tl.maximum(abs_max, chunk_abs)
    scale = abs_max / q_abs
    safe_max = tl.where(abs_max == 0.0, 1.0, abs_max)
    inv_scale = q_abs / safe_max
    tiny = inv_scale == float("inf")
    tl.store(scale_ptr + row, scale)
    if tiny:
        for chunk in range(0, NUM_CHUNKS):
            h = chunk * BLOCK_H + offs
            x = tl.load(x_ptr + row * hidden + h).to(tl.float32)
            al.multibuffer(x, 2)
            q = x / scale
            q = tl.minimum(tl.maximum(q, q_min), q_max)
            tl.store(out_ptr + row * hidden + h, q.to(tl.int8))
    else:
        for chunk in range(0, NUM_CHUNKS):
            h = chunk * BLOCK_H + offs
            x = tl.load(x_ptr + row * hidden + h)
            al.multibuffer(x, 2)
            q = x * inv_scale
            tl.store(out_ptr + row * hidden + h, q.to(tl.int8))


def _dst_type_params(dst_type: str) -> tuple[float, float, float]:
    value = str(dst_type).lower()
    if value in {"int8", "torch.int8"}:
        return 127.0, -128.0, 127.0
    if value in {"int4", "torch.int4"}:
        return 7.0, -8.0, 7.0
    raise ValueError("dynamic_quant Triton path supports dst_type in {int8, int4}")


def _vector_core_count(x: torch.Tensor) -> int:
    device_index = x.device.index
    if device_index is None:
        device_index = torch.npu.current_device()
    vector_core_num = int(torch.npu.get_device_properties(device_index).vector_core_num)
    if vector_core_num <= 0:
        raise RuntimeError(
            "dynamic_quant could not determine a positive Vector Core count"
        )
    return vector_core_num


def dynamic_quant(
    x: torch.Tensor, dst_type: str = "int8"
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize FP16/BF16 rows along the final dimension.

    Args:
        x: contiguous NPU tensor with shape ``[M, H]`` or ``[B, S, H]`` and
            dtype ``float16`` or ``bfloat16``.
        dst_type: ``"int8"`` or logical ``"int4"``.  INT4 values use
            unpacked signed int8 storage.

    Returns:
        ``(output, scale)``.  ``output`` has the same shape as ``x`` and int8
        storage; ``scale`` is float32 with shape ``x.shape[:-1]``.
    """

    q_abs, q_min, q_max = _dst_type_params(dst_type)
    if x.dim() not in (2, 3):
        raise ValueError(
            f"dynamic_quant expects rank-2 [M, H] or rank-3 [B, S, H], got rank {x.dim()}"
        )
    if x.dtype not in _SUPPORTED_FLOAT_DTYPES:
        raise TypeError(
            f"dynamic_quant supports float16 and bfloat16 inputs, got {x.dtype}"
        )
    if not x.is_contiguous():
        raise ValueError("dynamic_quant expects contiguous input")
    if x.device.type != "npu":
        raise ValueError(f"dynamic_quant expects an NPU tensor, got device {x.device}")

    shape = tuple(int(v) for v in x.shape)
    if any(v <= 0 for v in shape):
        raise ValueError("dynamic_quant expects positive dimensions")
    hidden = shape[-1]
    if q_abs == 7.0 and hidden % 8 != 0:
        raise ValueError("dynamic_quant logical int4 expects H divisible by 8")
    rows = int(x.numel() // hidden)
    output = torch.empty(x.shape, device=x.device, dtype=torch.int8)
    scale = torch.empty(shape[:-1], device=x.device, dtype=torch.float32)

    if hidden <= 8192:
        block_h = hidden
        if rows == 1:
            _dynamic_quant_single_row_kernel[(1,)](
                x,
                output,
                scale,
                hidden,
                BLOCK_H=block_h,
                q_abs=q_abs,
                q_min=q_min,
                q_max=q_max,
            )
            return output, scale
        if rows > _ROW_STRIDE_MIN_ROWS:
            target_programs = (
                rows + _ROW_STRIDE_TARGET_ROWS_PER_PROGRAM - 1
            ) // _ROW_STRIDE_TARGET_ROWS_PER_PROGRAM
            row_stride_grid = min(_vector_core_count(x), target_programs)
            if q_abs == 127.0 and hidden <= 4096 and rows == 2 * row_stride_grid:
                _dynamic_quant_kernel_scale_merged_pair[(row_stride_grid,)](
                    x,
                    output,
                    scale,
                    hidden,
                    BLOCK_H=block_h,
                    q_abs=q_abs,
                    q_min=q_min,
                    q_max=q_max,
                )
                return output, scale
            if q_abs == 127.0 and hidden > 4096:
                _dynamic_quant_kernel_row_stride_keepdims[(row_stride_grid,)](
                    x,
                    output,
                    scale,
                    rows,
                    hidden,
                    BLOCK_H=block_h,
                    q_abs=q_abs,
                    q_min=q_min,
                    q_max=q_max,
                )
                return output, scale
            _dynamic_quant_kernel_row_stride[(row_stride_grid,)](
                x,
                output,
                scale,
                rows,
                hidden,
                BLOCK_H=block_h,
                q_abs=q_abs,
                q_min=q_min,
                q_max=q_max,
            )
            return output, scale
        _dynamic_quant_kernel[(rows,)](
            x,
            output,
            scale,
            rows,
            hidden,
            BLOCK_H=block_h,
            q_abs=q_abs,
            q_min=q_min,
            q_max=q_max,
        )
        return output, scale

    chunk_h = 4096
    num_chunks = (hidden + chunk_h - 1) // chunk_h
    if num_chunks >= 65536:
        raise ValueError(
            "dynamic_quant hidden dimension exceeds Triton-Ascend block limit"
        )
    if hidden % chunk_h == 0:
        _dynamic_quant_loop_nomask_kernel[(rows,)](
            x,
            output,
            scale,
            hidden,
            BLOCK_H=chunk_h,
            NUM_CHUNKS=num_chunks,
            q_abs=q_abs,
            q_min=q_min,
            q_max=q_max,
        )
        return output, scale
    _dynamic_quant_loop_kernel[(rows,)](
        x,
        output,
        scale,
        hidden,
        BLOCK_H=chunk_h,
        NUM_CHUNKS=num_chunks,
        q_abs=q_abs,
        q_min=q_min,
        q_max=q_max,
    )
    return output, scale
