# Copyright © 2026 Huawei Technologies Co., Ltd.
import math
import torch
import triton
import triton.language as tl
import numpy as np

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "npu"
    if torch.npu.is_available()
    else "cpu"
)


@triton.jit
def _triton_gather_notune(
    y_ptr,
    x_ptr,
    indices_ptr,
    y_outer_size: tl.constexpr,
    x_axis_size: tl.constexpr,
    inner_size: tl.constexpr,
    indices_size: tl.constexpr,
    x_stride0: tl.constexpr,
    x_stride1: tl.constexpr,
    y_stride0: tl.constexpr,
    y_stride1: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int32)
    num_core = tl.num_programs(0)
    num_blocks = tl.cdiv(inner_size, BLOCK_SIZE)

    for iN in range(BLOCK_N):
        gid = pid + iN * num_core

        for h in range(indices_size):
            index = tl.load(indices_ptr + h)

            for block_idx in range(num_blocks):
                offset = block_idx * BLOCK_SIZE
                mask = (offset + tl.arange(0, BLOCK_SIZE) < inner_size) & (
                    gid < y_outer_size
                )

                x_off = gid * x_stride0 + index * x_stride1 + offset
                x = tl.load(
                    x_ptr + x_off + tl.arange(0, BLOCK_SIZE), mask=mask, other=0.0
                )

                y_off = gid * y_stride0 + h * y_stride1 + offset
                tl.store(y_ptr + y_off + tl.arange(0, BLOCK_SIZE), x, mask=mask)


@triton.jit
def _triton_gather_notune_axisn(
    y_ptr,
    x_ptr,
    indices_ptr,
    y_outer_size: tl.constexpr,
    x_axis_size: tl.constexpr,
    inner_size: tl.constexpr,
    indices_size: tl.constexpr,
    x_stride0: tl.constexpr,
    x_stride1: tl.constexpr,
    y_stride0: tl.constexpr,
    y_stride1: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int32)
    num_programs = tl.num_programs(0)

    for iN in range(BLOCK_N):
        gid = pid + iN * num_programs
        mask = gid < y_outer_size

        indices = tl.load(indices_ptr + tl.arange(0, indices_size), mask=mask)

        base_x = gid * x_stride0
        val = tl.load(x_ptr + base_x + indices, mask=mask)

        base_y = gid * y_stride0
        tl.store(y_ptr + base_y + tl.arange(0, indices_size), val, mask=mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 128}),
        triton.Config({"BLOCK_SIZE": 256}),
        triton.Config({"BLOCK_SIZE": 512}),
        triton.Config({"BLOCK_SIZE": 1024}),
        triton.Config({"BLOCK_SIZE": 2048}),
        triton.Config({"BLOCK_SIZE": 4096}),
    ],
    key=["inner_size"],
)
@triton.jit
def _triton_gather_autotune(
    y_ptr,
    x_ptr,
    indices_ptr,
    y_outer_size: tl.constexpr,
    x_axis_size: tl.constexpr,
    inner_size: tl.constexpr,
    indices_size: tl.constexpr,
    x_stride0: tl.constexpr,
    x_stride1: tl.constexpr,
    y_stride0: tl.constexpr,
    y_stride1: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int32)
    num_core = tl.num_programs(0)
    num_blocks = tl.cdiv(inner_size, BLOCK_SIZE)

    for iN in range(BLOCK_N):
        gid = pid + iN * num_core

        for h in range(indices_size):
            index = tl.load(indices_ptr + h)

            for block_idx in range(num_blocks):
                offset = block_idx * BLOCK_SIZE
                mask = (offset + tl.arange(0, BLOCK_SIZE) < inner_size) & (
                    gid < y_outer_size
                )

                x_off = gid * x_stride0 + index * x_stride1 + offset
                x = tl.load(
                    x_ptr + x_off + tl.arange(0, BLOCK_SIZE), mask=mask, other=0.0
                )

                y_off = gid * y_stride0 + h * y_stride1 + offset
                tl.store(y_ptr + y_off + tl.arange(0, BLOCK_SIZE), x, mask=mask)


def triton_gather(
    x, indices, axis, batch_dims=0, negative_index_support=False, block_size=0
):
    x = x.to(DEVICE)
    indices = indices.to(DEVICE)
    x_outer_size = math.prod(x.shape[0:axis])
    x_inner_size = math.prod(x.shape[axis + 1 :])
    x_axis_size = x.shape[axis]

    out_shape = list(x.shape)
    out_shape[axis] = len(indices)
    y_outer_size = math.prod(out_shape[0:axis])
    indices_size = len(indices)
    inner_size = x_inner_size

    y = torch.empty(out_shape, device=x.device, dtype=x.dtype)

    x_strides = (x_axis_size * inner_size, inner_size, 1)
    y_strides = (indices_size * inner_size, inner_size, 1)

    if DEVICE == "cuda":
        grid = (y_outer_size,)
        BLOCK_N = 1
        block_size = triton.next_power_of_2(block_size)  # support cuda
    else:
        import triton.runtime.driver as driver

        core_num = driver.active.utils.get_device_properties(
            torch.npu.current_device()
        )["num_vectorcore"]
        grid = (min(y_outer_size, core_num),)
        BLOCK_N = (y_outer_size + grid[0] - 1) // grid[0]

    if block_size == 0:
        _triton_gather_autotune[grid](
            y,
            x,
            indices,
            y_outer_size,
            x_axis_size,
            inner_size,
            indices_size,
            x_strides[0],
            x_strides[1],
            y_strides[0],
            y_strides[1],
            BLOCK_N,
        )
    else:
        if axis == len(x.shape) - 1:
            block_size = inner_size
            _triton_gather_notune_axisn[grid](
                y,
                x,
                indices,
                y_outer_size,
                x_axis_size,
                inner_size,
                indices_size,
                x_strides[0],
                x_strides[1],
                y_strides[0],
                y_strides[1],
                BLOCK_N,
                block_size,
            )
        else:
            # ub overflow
            max_size = 65536 // torch.empty((), dtype=x.dtype).element_size()
            if block_size > max_size:
                if inner_size < max_size:
                    block_size = inner_size
                else:
                    block_size = max_size
            _triton_gather_notune[grid](
                y,
                x,
                indices,
                y_outer_size,
                x_axis_size,
                inner_size,
                indices_size,
                x_strides[0],
                x_strides[1],
                y_strides[0],
                y_strides[1],
                BLOCK_N,
                block_size,
            )
    return y
