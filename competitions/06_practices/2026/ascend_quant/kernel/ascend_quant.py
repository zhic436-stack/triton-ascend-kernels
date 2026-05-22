import torch
import triton
import triton.language as tl

_QUANT_TYPE_INT8: tl.constexpr = tl.constexpr(-1)
_QUANT_TYPE_UINT8: tl.constexpr = tl.constexpr(0)
_QUANT_TYPE_INT32: tl.constexpr = tl.constexpr(1)

DTYPE_MAP = {
    "INT8": (torch.int8, -128, 127, -1),
    "UINT8": (torch.uint8, 0, 255, 0),
    "INT32": (torch.int32, -2147483648, 2147483647, 1),
}


def get_device():
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch, "npu") and torch.npu.is_available():
        device = "npu"
    else:
        device = "cpu"
    return device


"""
Banker's rounding (round half to even):
- If the fractional part < 0.5: round down (same as regular rounding). e.g., 1.234 -> 1.23 (2 decimal places).
- If the fractional part > 0.5: round up (same as regular rounding). e.g., 1.236 -> 1.24.
- If the fractional part == 0.5: round to the nearest even digit.
    - If the integer part is odd: round up (making it even). e.g., 1.35 -> 1.4 (1 decimal place).
    - If the integer part is even: round down (keeping it even). e.g., 1.25 -> 1.2.
- When the fractional part is slightly more than 0.5 (e.g., 0.50001), treat as >0.5 and round up.
"""


@triton.jit
def round_half_to_even(x):
    abs_x = tl.abs(x)
    integer = tl.floor(abs_x)  # integer part of absolute value
    frac = abs_x - integer  # fractional part of absolute value

    is_half = tl.abs(frac - 0.5) < 1e-7

    normal_round = tl.where(frac >= 0.5, tl.ceil(abs_x), tl.floor(abs_x))
    # restore sign
    normal_round = tl.where(x >= 0, normal_round, -normal_round)

    # Half case: check parity of the integer part
    is_odd = (integer % 2) == 1
    round_up = integer + 1.0
    half_round_abs = tl.where(is_odd, round_up, integer)

    # restore sign
    half_round = tl.where(x >= 0, half_round_abs, -half_round_abs)

    return tl.where(is_half, half_round, normal_round)


@triton.jit
def _quant_per_tensor_kernel(
    x_ptr,
    y_ptr,
    scale,
    zero_point,
    n_elements,
    q_min,
    q_max,
    QUANT_TYPE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)

    val = x.to(tl.float32) / scale + zero_point
    rounded = round_half_to_even(val)

    quantized = tl.clamp(rounded, q_min, q_max)

    if QUANT_TYPE == _QUANT_TYPE_INT32:
        tl.store(y_ptr + offsets, quantized.to(tl.int32), mask=mask)
    if QUANT_TYPE == _QUANT_TYPE_INT8:
        tl.store(y_ptr + offsets, quantized.to(tl.int8), mask=mask)
    if QUANT_TYPE == _QUANT_TYPE_UINT8:
        tl.store(y_ptr + offsets, quantized.to(tl.uint8), mask=mask)


def quant_per_tensor(x: torch.Tensor, scale, zero_point, dst_type: str) -> torch.Tensor:
    """
    Per-tensor quantization, using a single scale and zero_point for all elements.

    Args:
        x: Input tensor, dtype supports float16/float32/bfloat16.
        scale: Scalar value, dtype same as x or convertible to float.
        zero_point: Scalar value, dtype int32/int8/uint8/float32/bfloat16.
        dst_type: Output type, supports "INT8", "UINT8", "INT32".

    Returns:
        Quantized tensor with dtype specified by dst_type, same shape as x.
    """

    dst_type = dst_type.upper()
    if dst_type not in DTYPE_MAP:
        raise ValueError(f"dst_type must be INT8, UINT8 or INT32, got {dst_type}")
    out_dtype, q_min, q_max, q_type = DTYPE_MAP[dst_type]

    if x.numel() == 0:
        return torch.empty_like(x, dtype=out_dtype)

    # latten to 1D for processing
    ori_shape = x.shape
    x_1d = x.flatten()
    n_elements = x_1d.numel()
    y_1d = torch.empty(x_1d.shape, dtype=out_dtype, device=x_1d.device)

    if hasattr(torch, "npu") and torch.npu.is_available():
        BLOCK_SIZE = 2048

        # Launch kernel
        _quant_per_tensor_kernel[(triton.cdiv(n_elements, BLOCK_SIZE),)](
            x_1d,
            y_1d,
            scale,
            zero_point,
            n_elements,
            q_min,
            q_max,
            QUANT_TYPE=q_type,
            BLOCK_SIZE=BLOCK_SIZE,
        )
    else:
        BLOCK_SIZE = 65536 // x_1d.element_size()
        num_warps = min(max(BLOCK_SIZE // 256, 1), 8)

        # Launch kernel
        _quant_per_tensor_kernel[(triton.cdiv(n_elements, BLOCK_SIZE),)](
            x_1d,
            y_1d,
            scale,
            zero_point,
            n_elements,
            q_min,
            q_max,
            QUANT_TYPE=q_type,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=num_warps,
        )

    return y_1d.reshape(ori_shape)


@triton.jit
def _quant_per_channel_kernel(
    x_ptr,
    y_ptr,
    scale_ptr,
    zp_ptr,
    n_elements,
    axis_stride,  # Number of elements to stride when moving one step along the axis
    axis_length,  # Length of the axis dimension, i.e., number of channels
    q_min,
    q_max,
    QUANT_TYPE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)

    channel = (offsets // axis_stride) % axis_length

    scale = tl.load(scale_ptr + channel, mask=mask)
    zp = tl.load(zp_ptr + channel, mask=mask)

    val = x.to(tl.float32) / scale.to(tl.float32) + zp
    rounded = round_half_to_even(val)

    # Clamp to target type range
    quantized = tl.clamp(rounded, q_min, q_max)

    if QUANT_TYPE == _QUANT_TYPE_INT32:
        tl.store(y_ptr + offsets, quantized.to(tl.int32), mask=mask)
    elif QUANT_TYPE == _QUANT_TYPE_INT8:
        tl.store(y_ptr + offsets, quantized.to(tl.int8), mask=mask)
    elif QUANT_TYPE == _QUANT_TYPE_UINT8:
        tl.store(y_ptr + offsets, quantized.to(tl.uint8), mask=mask)


def quant_per_channel(
    x: torch.Tensor,
    scales: torch.Tensor,
    zero_points: torch.Tensor,
    dst_type: str,
    axis: int,
) -> torch.Tensor:
    """
    Per-channel quantization, each channel uses its own scale and zero_point.

    Args:
        x: Input tensor, dtype supports float16/float32/bfloat16.
        scale: 1D tensor, length = x.shape[axis], dtype same as x or convertible to float.
        zero_point: 1D tensor, same length as scale, dtype int32/int8/uint8/float32/bfloat16.
        dst_type: Output type, supports "INT8", "UINT8", "INT32".
        axis: Channel axis for quantization, supports negative indices.

    Returns:
        Quantized tensor with dtype specified by dst_type, same shape as x.
    """

    dst_type = dst_type.upper()
    if dst_type not in DTYPE_MAP:
        raise ValueError(f"dst_type must be INT8, UINT8 or INT32, got {dst_type}")

    out_dtype, q_min, q_max, q_type = DTYPE_MAP[dst_type]

    if x.numel() == 0:
        return torch.empty_like(x, dtype=out_dtype)

    # Axis normalization
    if axis < 0:
        axis = x.ndim + axis
    if not (0 <= axis < x.ndim):
        raise ValueError(f"axis {axis} out of range [0, {x.ndim})")

    # Ensure input is contiguous (simplifies index calculation)
    x = x.contiguous()
    shape = x.shape
    axis_len = shape[axis]

    # Validate scale and zero_point
    if scales.dim() != 1 or scales.size(0) != axis_len:
        raise ValueError(
            f"scale must be 1D tensor of length {axis_len}, got shape {scales.shape}"
        )
    if zero_points.dim() != 1 or zero_points.size(0) != axis_len:
        raise ValueError(
            f"zero_point must be 1D tensor of length {axis_len}, got shape {zero_points.shape}"
        )

    scales = scales.flatten()
    zero_points = zero_points.flatten()

    # Compute axis_stride
    # For a contiguous tensor, stride[axis] is the number of elements to move when stepping one element along the axis
    axis_stride = x.stride()[axis]

    # Prepare output
    n_elements = x.numel()
    y = torch.empty_like(x, dtype=out_dtype)

    if hasattr(torch, "npu") and torch.npu.is_available():
        BLOCK_SIZE = 2048
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

        # Launch kernel
        _quant_per_channel_kernel[grid](
            x,
            y,
            scales,
            zero_points,
            n_elements,
            axis_stride,
            axis_len,
            q_min,
            q_max,
            QUANT_TYPE=q_type,
            BLOCK_SIZE=BLOCK_SIZE,
        )
    else:
        # Triton launch parameters
        # Element size (bytes) used to tune BLOCK_SIZE
        elem_size = x.element_size()
        BLOCK_SIZE = 65536 // elem_size  # ~64KB per block
        BLOCK_SIZE = max(BLOCK_SIZE, 64)  # ensure at least 64 elements
        num_warps = min(max(BLOCK_SIZE // 256, 1), 8)

        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

        # Launch kernel
        _quant_per_channel_kernel[grid](
            x,
            y,
            scales,
            zero_points,
            n_elements,
            axis_stride,
            axis_len,
            q_min,
            q_max,
            QUANT_TYPE=q_type,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=num_warps,
        )

    return y


if __name__ == "__main__":
    device = get_device()
    x = torch.tensor([-1.0, 0.0, 1.0, 2.0]).to(device)
    y_torch = torch.quantize_per_tensor(x, 0.1, 10, torch.qint8)
    y_triton = quant_per_tensor(x, 0.1, 10, "int8")

    print(f"y_torch:{y_torch.int_repr()}")
    print(f"y_triton:{y_triton}")
