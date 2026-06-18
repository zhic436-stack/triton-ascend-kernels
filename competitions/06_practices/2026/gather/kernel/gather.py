# Copyright © 206 Huawei Technologies Co., Ltd.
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
def _triton_gather(
    y_ptr,
    x_ptr,
    indices_ptr,
    axis,
    batch_dims,
    negative_index_support,
    # params
    y_outer_size: tl.constexpr,
    x_outer_size: tl.constexpr,
    x_axis_size: tl.constexpr,
    inner_size: tl.constexpr,
    indices_size: tl.constexpr,
    x_stride0: tl.constexpr,
    x_stride1: tl.constexpr,
    y_stride0: tl.constexpr,
    y_stride1: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int32)

    yblk_ptr = tl.make_block_ptr(
        y_ptr,
        (y_outer_size, indices_size, inner_size),  # y_shape,
        (y_stride0, y_stride1, 1),  # y_strides,
        (pid, 0, 0),  # y_offsets,
        (1, 1, inner_size),  # yblk_shape,
        (2, 1, 0),
    )
    for h in range(indices_size):
        index = tl.load(indices_ptr + h)

        xblk_ptr = tl.make_block_ptr(
            x_ptr,
            (x_outer_size, x_axis_size, inner_size),  # x_shape,
            (x_stride0, x_stride1, 1),  # x_strides,
            (pid, index, 0),  # x_offsets,
            (1, 1, inner_size),  # xblk_shape,
            (2, 1, 0),  # order
        )
        x_blk = tl.load(xblk_ptr)
        tl.store(yblk_ptr, x_blk)
        yblk_ptr = tl.advance(yblk_ptr, (0, 1, 0))


def triton_gather(
    x, indices, axis, batch_dims=0, negative_index_support=False, block_size=0
):
    """
    gather data according to axis.

    Args:
        x (torch.Tensor): ND input.
        indices (torch.Tensor): ND gather indices tensor
        axis (scalar): scalar gather axis
        batch_dims (scalar, optional): default 0, gather
        negative_index_support (bool, optional): default false

    Returns:
        ND torch.Tensor: gathered output tensor
    """

    x = x.to(DEVICE)
    indices = indices.to(DEVICE)
    x_outer_size = math.prod(x.shape[0:axis])
    x_inner_start_axis = axis + 1
    x_inner_size = math.prod(x.shape[x_inner_start_axis:]) if axis < len(x.shape) else 1

    out_shape = list(x.shape[:])
    out_shape[axis] = len(indices)

    y_outer_size = math.prod(out_shape[0:axis])
    y_inner_size = x_inner_size

    x_axis_size = x.shape[axis]

    x_shape = (x_outer_size, x.shape[axis], x_inner_size)
    y_shape = (y_outer_size, len(indices), y_inner_size)
    x_strides = (x.stride()[axis - 1] if axis > 0 else 1, x.stride()[axis], 1)
    y_strides = (y_shape[1] * y_shape[2], y_shape[2], 1)

    indices_size = len(indices)
    inner_size = x_inner_size

    BLOCK_SIZE = 512

    y = torch.empty(out_shape, device=x.device, dtype=x.dtype)

    if DEVICE == "cuda":
        inner_size = triton.next_power_of_2(x_inner_size)

    _triton_gather[(x_outer_size,)](
        y,
        x,
        indices,
        axis,
        batch_dims,
        negative_index_support,
        # params
        y_outer_size,
        x_outer_size,
        x_axis_size,
        inner_size,
        indices_size,
        x_strides[0],
        x_strides[1],
        y_strides[0],
        y_strides[1],
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return y
