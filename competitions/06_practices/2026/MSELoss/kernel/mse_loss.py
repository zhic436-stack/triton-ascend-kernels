# -*- coding: utf-8 -*-
# triton实现MSELoss

import logging
import torch
import torch_npu

import triton
import triton.language as tl


if torch.cuda.is_available():
    logging.info("cuda is available")
    DEVICE = torch.device("cuda")
elif torch.npu.is_available():
    logging.info("npu is available")
    DEVICE = torch.device("npu")
else:
    logging.info("cpu is available")
    DEVICE = torch.device("cpu")


@triton.jit
def mse_loss_kernel_mean(
    x_ptr,
    y_ptr,
    output_ptr,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N

    x = tl.load(x_ptr + offsets, mask=mask).to(tl.float32)
    y = tl.load(y_ptr + offsets, mask=mask).to(tl.float32)

    sqr_diff = (x - y) * (x - y)
    block_sum = tl.sum(sqr_diff) / N

    tl.atomic_add(output_ptr, block_sum)


@triton.jit
def mse_loss_kernel_sum(
    x_ptr,
    y_ptr,
    output_ptr,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N

    x = tl.load(x_ptr + offsets, mask=mask).to(tl.float32)
    y = tl.load(y_ptr + offsets, mask=mask).to(tl.float32)

    sqr_diff = (x - y) * (x - y)
    block_sum = tl.sum(sqr_diff)

    tl.atomic_add(output_ptr, block_sum)


@triton.jit
def mse_loss_kernel_none(
    x_ptr,
    y_ptr,
    output_ptr,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N

    x = tl.load(x_ptr + offsets, mask=mask).to(tl.float32)
    y = tl.load(y_ptr + offsets, mask=mask).to(tl.float32)

    sqr_diff = (x - y) * (x - y)

    tl.store(output_ptr + offsets, sqr_diff, mask=mask)


def mse_loss(x: torch.Tensor, y: torch.Tensor, reduction: str = "mean"):
    original_shape = x.shape
    x_1d = x.reshape(-1)
    y_1d = y.reshape(-1)
    N = x_1d.numel()

    BLOCK_SIZE = min(2048, triton.next_power_of_2(N))
    grid = (triton.cdiv(N, BLOCK_SIZE),)

    if reduction == "none":
        output = torch.empty_like(x_1d)
        mse_loss_kernel_none[grid](x_1d, y_1d, output, N, BLOCK_SIZE=BLOCK_SIZE)
        return output.reshape(original_shape)
    elif reduction == "sum":
        output = torch.zeros(1, device=x.device, dtype=torch.float32)
        mse_loss_kernel_sum[grid](x_1d, y_1d, output, N, BLOCK_SIZE=BLOCK_SIZE)
        return output.to(x.dtype).squeeze()
    elif reduction == "mean":
        output = torch.zeros(1, device=x.device, dtype=torch.float32)
        mse_loss_kernel_mean[grid](x_1d, y_1d, output, N, BLOCK_SIZE=BLOCK_SIZE)
        return output.to(x.dtype).squeeze()

    raise ValueError(
        f"Invalid reduction mode: {reduction}. Must be 'none', 'mean', or 'sum'."
    )
