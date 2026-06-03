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
    N: tl.constexpr,  # 元素数量总数
    BLOCK_SIZE: tl.constexpr,  # 每个programs中，每个循环计算的元素数量
):
    pid = tl.program_id(axis=0)
    num_programs = tl.num_programs(axis=0)  # programs实例数量

    if pid == 0:
        tl.store(output_ptr, 0.0)
    tl.debug_barrier()

    block_sum = 0.0
    num_blocks = tl.cdiv(N, BLOCK_SIZE)  # 总共有多少个BLOCK_SIZE的块

    for block_id in range(pid, num_blocks, num_programs):
        block_start = block_id * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < N  # 确保尾块不超出范围

        x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        y = tl.load(y_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

        sqr_diff = (x - y) * (x - y)
        block_sum += tl.sum(sqr_diff)

    tl.atomic_add(output_ptr, block_sum / N)


@triton.jit
def mse_loss_kernel_sum(
    x_ptr,
    y_ptr,
    output_ptr,
    N: tl.constexpr,  # 元素数量总数
    BLOCK_SIZE: tl.constexpr,  # 每个programs中，每个循环计算的元素数量
):
    pid = tl.program_id(axis=0)
    num_programs = tl.num_programs(axis=0)  # programs实例数量

    if pid == 0:
        tl.store(output_ptr, 0.0)
    tl.debug_barrier()

    block_sum = 0.0
    num_blocks = tl.cdiv(N, BLOCK_SIZE)  # 总共有多少个BLOCK_SIZE的块

    for block_id in range(pid, num_blocks, num_programs):
        block_start = block_id * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < N  # 确保尾块不超出范围

        x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        y = tl.load(y_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

        sqr_diff = (x - y) * (x - y)
        block_sum += tl.sum(sqr_diff)

    tl.atomic_add(output_ptr, block_sum)


@triton.jit
def mse_loss_kernel_none(
    x_ptr,
    y_ptr,
    output_ptr,
    N: tl.constexpr,  # 元素数量总数
    BLOCK_SIZE: tl.constexpr,  # 每个programs中，每个循环计算的元素数量
):
    pid = tl.program_id(axis=0)
    num_programs = tl.num_programs(axis=0)  # programs实例数量

    num_blocks = tl.cdiv(N, BLOCK_SIZE)  # 总共有多少个BLOCK_SIZE的块

    for block_id in range(pid, num_blocks, num_programs):
        block_start = block_id * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < N  # 确保尾块不超出范围

        x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        y = tl.load(y_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

        sqr_diff = (x - y) * (x - y)
        tl.store(output_ptr + offsets, sqr_diff, mask=mask)


def mse_loss(x: torch.Tensor, y: torch.Tensor, reduction: str = "mean"):
    original_shape = x.shape
    x_1d = x.reshape(-1)
    y_1d = y.reshape(-1)
    N = x_1d.numel()

    num_vector_cores = triton.runtime.driver.active.utils.get_device_properties("npu")[
        "num_vectorcore"
    ]
    grid = (num_vector_cores,)
    # 按UB为192KB，15%公共消耗，按照160*1024B计算参数空间，在一个program中，每个参数（x、y参数）可存储160*1024/4/2=20480个float32
    if N <= 2**10:
        BLOCK_SIZE = 512
    elif N <= 2**14:
        BLOCK_SIZE = 1024
    elif N <= 2**17:
        BLOCK_SIZE = 2048
    elif N <= 2**20:
        BLOCK_SIZE = 4096
    elif N <= 2**24:
        BLOCK_SIZE = 8192
    else:
        BLOCK_SIZE = 8192

    if reduction == "none":
        output = torch.empty_like(x_1d)
        mse_loss_kernel_none[grid](x_1d, y_1d, output, N, BLOCK_SIZE)
        return output.reshape(original_shape)
    elif reduction == "sum":
        output = torch.empty(1, device=x.device, dtype=torch.float32)
        mse_loss_kernel_sum[grid](x_1d, y_1d, output, N, BLOCK_SIZE)
        return output.to(x.dtype).squeeze()
    elif reduction == "mean":
        output = torch.empty(1, device=x.device, dtype=torch.float32)
        mse_loss_kernel_mean[grid](x_1d, y_1d, output, N, BLOCK_SIZE)
        return output.to(x.dtype).squeeze()
    else:
        raise ValueError(
            f"Invalid reduction mode: {reduction}. Must be 'none', 'mean', or 'sum'."
        )
