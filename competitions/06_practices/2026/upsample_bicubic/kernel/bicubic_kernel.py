import torch
import triton
import triton.language as tl

try:
    import torch_npu

    HAS_NPU = True
except ImportError:
    HAS_NPU = False


@triton.jit
def bicubic_vertical_kernel(
    input_ptr,
    intermediate_ptr,
    N,
    C,
    H_in: tl.constexpr,
    W_in: tl.constexpr,
    H_out: tl.constexpr,
    align_corners: tl.constexpr,
    inv_scale_h,
    stride_n: tl.constexpr,
    stride_c: tl.constexpr,
    stride_h: tl.constexpr,
    stride_w: tl.constexpr,
    TILE_H: tl.constexpr,
    TILE_W: tl.constexpr,
    num_w_tiles: tl.constexpr,
):
    pid = tl.program_id(0)

    num_h_tiles = tl.cdiv(H_out, TILE_H)

    n = pid // (C * num_h_tiles)
    remainder = pid % (C * num_h_tiles)
    c = remainder // num_h_tiles
    tile_h = remainder % num_h_tiles

    h_start = tile_h * TILE_H
    h_offs = h_start + tl.arange(0, TILE_H)
    h_mask = h_offs < H_out
    hf = h_offs.to(tl.float32)

    if align_corners:
        if H_out > 1:
            y_in = hf * (H_in - 1) * 1.0 / (H_out - 1)
        else:
            y_in = hf * 0.0
    else:
        y_in = (hf + 0.5) * inv_scale_h - 0.5

    y_int = tl.floor(y_in).to(tl.int32)
    y_frac = y_in - y_int.to(tl.float32)

    if align_corners:
        eps = 1e-7
        y_near_lower = y_in < eps
        y_near_upper = y_in > (H_in - 1 - eps)
        y_int = tl.where(y_near_lower, 0, y_int)
        y_int = tl.where(y_near_upper, H_in - 1, y_int)
        y_frac = tl.where(y_near_lower | y_near_upper, 0.0, y_frac)
        yc_0 = tl.where(
            y_int - 1 < 0, 0, tl.where(y_int - 1 >= H_in, H_in - 1, y_int - 1)
        )
        yc_1 = tl.where(y_int < 0, 0, tl.where(y_int >= H_in, H_in - 1, y_int))
        yc_2 = tl.where(
            y_int + 1 < 0, 0, tl.where(y_int + 1 >= H_in, H_in - 1, y_int + 1)
        )
        yc_3 = tl.where(
            y_int + 2 < 0, 0, tl.where(y_int + 2 >= H_in, H_in - 1, y_int + 2)
        )
    else:
        yc_0 = tl.where(
            y_int - 1 < 0, 0, tl.where(y_int - 1 >= H_in, H_in - 1, y_int - 1)
        )
        yc_1 = tl.where(y_int < 0, 0, tl.where(y_int >= H_in, H_in - 1, y_int))
        yc_2 = tl.where(
            y_int + 1 < 0, 0, tl.where(y_int + 1 >= H_in, H_in - 1, y_int + 1)
        )
        yc_3 = tl.where(
            y_int + 2 < 0, 0, tl.where(y_int + 2 >= H_in, H_in - 1, y_int + 2)
        )

    a = -0.75

    t0 = y_frac + 1.0
    wy_0 = a * t0 * t0 * t0 - 5.0 * a * t0 * t0 + 8.0 * a * t0 - 4.0 * a

    t1 = y_frac
    wy_1 = (a + 2.0) * t1 * t1 * t1 - (a + 3.0) * t1 * t1 + 1.0

    t2 = 1.0 - y_frac
    wy_2 = (a + 2.0) * t2 * t2 * t2 - (a + 3.0) * t2 * t2 + 1.0

    t3 = 2.0 - y_frac
    wy_3 = a * t3 * t3 * t3 - 5.0 * a * t3 * t3 + 8.0 * a * t3 - 4.0 * a

    base = n * stride_n + c * stride_c
    out_row_stride = W_in

    y_addr_0 = yc_0 * stride_h
    y_addr_1 = yc_1 * stride_h
    y_addr_2 = yc_2 * stride_h
    y_addr_3 = yc_3 * stride_h

    for tile_w_idx in range(num_w_tiles):
        w_start = tile_w_idx * TILE_W
        w_offs = w_start + tl.arange(0, TILE_W)
        w_mask = w_offs < W_in
        mask = h_mask[:, None] & w_mask[None, :]

        x_addr = w_offs[None, :] * stride_w

        v0 = tl.load(
            input_ptr + base + y_addr_0[:, None] + x_addr, mask=mask, other=0.0
        )
        v1 = tl.load(
            input_ptr + base + y_addr_1[:, None] + x_addr, mask=mask, other=0.0
        )
        v2 = tl.load(
            input_ptr + base + y_addr_2[:, None] + x_addr, mask=mask, other=0.0
        )
        v3 = tl.load(
            input_ptr + base + y_addr_3[:, None] + x_addr, mask=mask, other=0.0
        )

        result = (
            wy_0[:, None] * v0
            + wy_1[:, None] * v1
            + wy_2[:, None] * v2
            + wy_3[:, None] * v3
        )

        out_offset = (
            n * (C * H_out * W_in)
            + c * (H_out * W_in)
            + h_offs[:, None] * out_row_stride
            + w_offs[None, :]
        )
        tl.store(intermediate_ptr + out_offset, result, mask=mask)


@triton.jit
def bicubic_horizontal_kernel(
    input_ptr,
    output_ptr,
    N,
    C,
    H_dim: tl.constexpr,
    W_dim: tl.constexpr,
    W_out: tl.constexpr,
    align_corners: tl.constexpr,
    inv_scale_w,
    stride_n: tl.constexpr,
    stride_c: tl.constexpr,
    stride_row: tl.constexpr,
    stride_col: tl.constexpr,
    TILE_ROW: tl.constexpr,
    TILE_COL: tl.constexpr,
    num_col_tiles: tl.constexpr,
):
    pid = tl.program_id(0)

    num_row_tiles = tl.cdiv(W_out, TILE_ROW)

    n = pid // (C * num_row_tiles)
    remainder = pid % (C * num_row_tiles)
    c = remainder // num_row_tiles
    tile_row = remainder % num_row_tiles

    row_start = tile_row * TILE_ROW
    row_offs = row_start + tl.arange(0, TILE_ROW)
    row_mask = row_offs < W_out
    rf = row_offs.to(tl.float32)

    if align_corners:
        if W_out > 1:
            x_in = rf * (W_dim - 1) * 1.0 / (W_out - 1)
        else:
            x_in = rf * 0.0
    else:
        x_in = (rf + 0.5) * inv_scale_w - 0.5

    x_int = tl.floor(x_in).to(tl.int32)
    x_frac = x_in - x_int.to(tl.float32)

    if align_corners:
        eps = 1e-7
        x_near_lower = x_in < eps
        x_near_upper = x_in > (W_dim - 1 - eps)
        x_int = tl.where(x_near_lower, 0, x_int)
        x_int = tl.where(x_near_upper, W_dim - 1, x_int)
        x_frac = tl.where(x_near_lower | x_near_upper, 0.0, x_frac)
        xc_0 = tl.where(
            x_int - 1 < 0, 0, tl.where(x_int - 1 >= W_dim, W_dim - 1, x_int - 1)
        )
        xc_1 = tl.where(x_int < 0, 0, tl.where(x_int >= W_dim, W_dim - 1, x_int))
        xc_2 = tl.where(
            x_int + 1 < 0, 0, tl.where(x_int + 1 >= W_dim, W_dim - 1, x_int + 1)
        )
        xc_3 = tl.where(
            x_int + 2 < 0, 0, tl.where(x_int + 2 >= W_dim, W_dim - 1, x_int + 2)
        )
    else:
        xc_0 = tl.where(
            x_int - 1 < 0, 0, tl.where(x_int - 1 >= W_dim, W_dim - 1, x_int - 1)
        )
        xc_1 = tl.where(x_int < 0, 0, tl.where(x_int >= W_dim, W_dim - 1, x_int))
        xc_2 = tl.where(
            x_int + 1 < 0, 0, tl.where(x_int + 1 >= W_dim, W_dim - 1, x_int + 1)
        )
        xc_3 = tl.where(
            x_int + 2 < 0, 0, tl.where(x_int + 2 >= W_dim, W_dim - 1, x_int + 2)
        )

    a = -0.75

    s0 = x_frac + 1.0
    wx_0 = a * s0 * s0 * s0 - 5.0 * a * s0 * s0 + 8.0 * a * s0 - 4.0 * a

    s1 = x_frac
    wx_1 = (a + 2.0) * s1 * s1 * s1 - (a + 3.0) * s1 * s1 + 1.0

    s2 = 1.0 - x_frac
    wx_2 = (a + 2.0) * s2 * s2 * s2 - (a + 3.0) * s2 * s2 + 1.0

    s3 = 2.0 - x_frac
    wx_3 = a * s3 * s3 * s3 - 5.0 * a * s3 * s3 + 8.0 * a * s3 - 4.0 * a

    base = n * stride_n + c * stride_c

    xc_addr_0 = xc_0 * stride_row
    xc_addr_1 = xc_1 * stride_row
    xc_addr_2 = xc_2 * stride_row
    xc_addr_3 = xc_3 * stride_row

    out_row_stride = H_dim

    for tile_col_idx in range(num_col_tiles):
        col_start = tile_col_idx * TILE_COL
        col_offs = col_start + tl.arange(0, TILE_COL)
        col_mask = col_offs < H_dim
        mask = row_mask[:, None] & col_mask[None, :]

        col_addr = col_offs[None, :] * stride_col

        v0 = tl.load(
            input_ptr + base + xc_addr_0[:, None] + col_addr, mask=mask, other=0.0
        )
        v1 = tl.load(
            input_ptr + base + xc_addr_1[:, None] + col_addr, mask=mask, other=0.0
        )
        v2 = tl.load(
            input_ptr + base + xc_addr_2[:, None] + col_addr, mask=mask, other=0.0
        )
        v3 = tl.load(
            input_ptr + base + xc_addr_3[:, None] + col_addr, mask=mask, other=0.0
        )

        result = (
            wx_0[:, None] * v0
            + wx_1[:, None] * v1
            + wx_2[:, None] * v2
            + wx_3[:, None] * v3
        )

        out_offset = (
            n * (C * W_out * H_dim)
            + c * (W_out * H_dim)
            + row_offs[:, None] * out_row_stride
            + col_offs[None, :]
        )
        tl.store(output_ptr + out_offset, result, mask=mask)


def upsample_bicubic2d_triton(
    input_tensor: torch.Tensor,
    scale_factor: float,
    align_corners: bool = False,
) -> torch.Tensor:
    N, C, H_in, W_in = input_tensor.shape

    if isinstance(scale_factor, (int, float)):
        scale_h = float(scale_factor)
        scale_w = float(scale_factor)
    else:
        scale_h, scale_w = scale_factor

    H_out = int(H_in * scale_h)
    W_out = int(W_in * scale_w)

    intermediate = torch.empty(
        N,
        C,
        H_out,
        W_in,
        device=input_tensor.device,
        dtype=input_tensor.dtype,
    )

    TILE_H = 64 if H_out >= 64 else 32
    TILE_W = 64 if W_in >= 64 else 32

    num_h_tiles = triton.cdiv(H_out, TILE_H)
    num_w_tiles = triton.cdiv(W_in, TILE_W)
    total_rows = N * C * num_h_tiles
    grid = (total_rows,)

    bicubic_vertical_kernel[grid](
        input_tensor,
        intermediate,
        N,
        C,
        H_in,
        W_in,
        H_out,
        align_corners,
        1.0 / scale_h,
        stride_n=C * H_in * W_in,
        stride_c=H_in * W_in,
        stride_h=W_in,
        stride_w=1,
        TILE_H=TILE_H,
        TILE_W=TILE_W,
        num_w_tiles=num_w_tiles,
    )

    intermediate_t = intermediate.permute(0, 1, 3, 2).contiguous()

    output_t = torch.empty(
        N,
        C,
        W_out,
        H_out,
        device=input_tensor.device,
        dtype=input_tensor.dtype,
    )

    TILE_ROW = 64 if W_out >= 64 else 32
    TILE_COL = 64 if H_out >= 64 else 32

    num_row_tiles = triton.cdiv(W_out, TILE_ROW)
    num_col_tiles = triton.cdiv(H_out, TILE_COL)
    total_prog = N * C * num_row_tiles
    grid2 = (total_prog,)

    bicubic_horizontal_kernel[grid2](
        intermediate_t,
        output_t,
        N,
        C,
        H_out,
        W_in,
        W_out,
        align_corners,
        1.0 / scale_w,
        stride_n=C * W_in * H_out,
        stride_c=W_in * H_out,
        stride_row=H_out,
        stride_col=1,
        TILE_ROW=TILE_ROW,
        TILE_COL=TILE_COL,
        num_col_tiles=num_col_tiles,
    )

    output = output_t.permute(0, 1, 3, 2).contiguous()

    return output
