import time
import os

import torch
import triton
import triton.language as tl

# NPU coreDim 上限
MAX_CORE_DIM = 65535


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


@triton.jit
def softmax_npu_kernel(
    input_ptr,
    output_ptr,
    stride_in,
    stride_out,
    n_cols,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)

    offsets = tl.arange(0, BLOCK)
    neg_inf = float("-inf")

    max_val = neg_inf

    for start in range(0, n_cols, BLOCK):
        cols = start + offsets
        mask = cols < n_cols

        ptr = input_ptr + row * stride_in + cols
        x = tl.load(ptr, mask=mask, other=neg_inf)

        max_val = tl.maximum(max_val, tl.max(x, axis=0))

    sum_val = 0.0
    for start in range(0, n_cols, BLOCK):
        cols = start + offsets
        mask = cols < n_cols

        ptr = input_ptr + row * stride_in + cols
        x = tl.load(ptr, mask=mask, other=neg_inf)

        sum_val += tl.sum(tl.exp(x - max_val), axis=0)

    sum_val = tl.maximum(sum_val, 1e-10)

    for start in range(0, n_cols, BLOCK):
        cols = start + offsets
        mask = cols < n_cols

        in_ptr = input_ptr + row * stride_in + cols
        out_ptr = output_ptr + row * stride_out + cols

        x = tl.load(in_ptr, mask=mask, other=0.0)
        y = tl.exp(x - max_val) / sum_val

        tl.store(out_ptr, y, mask=mask)


@triton.jit
def softmax_npu_persistent_kernel(
    input_ptr,
    output_ptr,
    stride_in,
    stride_out,
    n_rows,
    n_cols,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    rows_per_program = tl.cdiv(n_rows, tl.num_programs(0))
    row_start = pid * rows_per_program
    row_end = tl.minimum(row_start + rows_per_program, n_rows)

    offsets = tl.arange(0, BLOCK)
    neg_inf = float("-inf")

    for row in range(row_start, row_end):
        max_val = neg_inf

        for start in range(0, n_cols, BLOCK):
            cols = start + offsets
            mask = cols < n_cols
            ptr = input_ptr + row * stride_in + cols
            x = tl.load(ptr, mask=mask, other=neg_inf)
            max_val = tl.maximum(max_val, tl.max(x, axis=0))

        sum_val = 0.0
        for start in range(0, n_cols, BLOCK):
            cols = start + offsets
            mask = cols < n_cols
            ptr = input_ptr + row * stride_in + cols
            x = tl.load(ptr, mask=mask, other=neg_inf)
            sum_val += tl.sum(tl.exp(x - max_val), axis=0)

        sum_val = tl.maximum(sum_val, 1e-10)

        for start in range(0, n_cols, BLOCK):
            cols = start + offsets
            mask = cols < n_cols
            in_ptr = input_ptr + row * stride_in + cols
            out_ptr = output_ptr + row * stride_out + cols
            x = tl.load(in_ptr, mask=mask, other=0.0)
            y = tl.exp(x - max_val) / sum_val
            tl.store(out_ptr, y, mask=mask)


def softmaxV2(x: torch.Tensor, dim=-1):
    x = x.contiguous()

    dim = x.dim() + dim if dim < 0 else dim

    if dim != x.dim() - 1:
        x = x.movedim(dim, -1).contiguous()

    n_cols = x.shape[-1]
    n_rows = x.numel() // n_cols

    x_2d = x.view(n_rows, n_cols)
    y = torch.empty_like(x_2d)

    BLOCK = 2048

    if n_rows <= MAX_CORE_DIM:
        softmax_npu_kernel[(n_rows,)](
            x_2d,
            y,
            x_2d.stride(0),
            y.stride(0),
            n_cols,
            BLOCK=BLOCK,
        )
    else:
        num_programs = MAX_CORE_DIM
        softmax_npu_persistent_kernel[(num_programs,)](
            x_2d,
            y,
            x_2d.stride(0),
            y.stride(0),
            n_rows,
            n_cols,
            BLOCK=BLOCK,
        )

    y = y.view(x.shape)

    if dim != x.dim() - 1:
        y = y.movedim(-1, dim)

    return y
