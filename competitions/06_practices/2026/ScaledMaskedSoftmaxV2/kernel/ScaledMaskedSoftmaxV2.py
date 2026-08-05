import triton
import triton.language as tl
import torch
from helper import check_device


@triton.jit
def scaled_masked_softmax_v2(
    x_ptr,
    mask_ptr,
    y_ptr,
    stride_x_row,
    stride_mask_row,
    stride_y_row,
    n_rows,
    n_cols,
    scale,
    BLOCK_SIZE: tl.constexpr,
):

    row_start = tl.program_id(0)
    row_step = tl.num_programs(0)

    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask_boundary = col_offsets < n_cols

    for row_idx in tl.range(row_start, n_rows, row_step):
        row_start_ptr_x = x_ptr + row_idx * stride_x_row
        input_ptrs = row_start_ptr_x + col_offsets
        row_start_ptr_mask = mask_ptr + row_idx * stride_mask_row
        mask_ptrs = row_start_ptr_mask + col_offsets
        row_start_ptr_y = y_ptr + row_idx * stride_y_row
        output_ptrs = row_start_ptr_y + col_offsets

        x_row = tl.load(input_ptrs, mask=mask_boundary, other=-float("inf"))
        mask_row = tl.load(mask_ptrs, mask=mask_boundary, other=0.0)

        x_scaled = x_row * scale
        x_masked = tl.where(mask_row, -float("inf"), x_scaled)
        row_max = tl.max(x_masked, axis=0)
        x_stable = x_masked - row_max
        numerator = tl.exp(x_stable)
        denominator = tl.sum(numerator, axis=0)
        y_row = numerator / denominator

        tl.store(output_ptrs, y_row, mask=mask_boundary)


def fused_scale_mask_softmax(x, mask, scale):
    y = torch.empty_strided(x.size(), x.stride(), device=x.device, dtype=x.dtype)

    B, N, S1, S2 = x.shape
    BLOCK_SIZE = S2
    assert BLOCK_SIZE < 65535
    if check_device() == "cuda":
        BLOCK_SIZE = triton.next_power_of_2(S2)
        device_ = torch.cuda
    elif check_device() == "npu":
        device_ = torch.npu
    else:
        raise ValueError("Unsupported device type.")

    grid = min(40, S2)
    scaled_masked_softmax_v2[(grid,)](
        x, mask, y, S2, S2, S2, B * N * S1, S2, scale, BLOCK_SIZE, multibuffer=False
    )

    return y
