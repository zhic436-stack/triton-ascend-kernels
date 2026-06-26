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
FP8_DTYPE = torch.float16  # torch.float8_e5m2, torch.float8_e4m3fn


@triton.jit
def _per_token_group_quant_fp8(
    x_ptr,
    x_q_ptr,
    x_s_ptr,
    group_size,
    y_num_columns,
    y_row_stride,
    eps,
    fp8_min: tl.constexpr,
    fp8_max: tl.constexpr,
    BLOCK: tl.constexpr,
    N: tl.constexpr,
):
    groups_per_row = y_num_columns // group_size
    local_pid = tl.program_id(0)  # 每个 block 负责 M 个中的一个

    # ====================== 循环处理多个 group ======================
    # 正确计算全局 group ID
    g_id = local_pid

    # 计算属于第几行、第几个group
    row = g_id // groups_per_row
    row_g_id = g_id % groups_per_row

    # ====================== 【关键】每次循环都重新计算指针，不使用 += ======================
    x_g_ptr = (
        x_ptr + (row.to(tl.int64) * y_row_stride) + (row_g_id.to(tl.int64) * group_size)
    )
    x_q_g_ptr = x_q_ptr + g_id.to(tl.int64) * group_size
    x_s_g_ptr = x_s_ptr + g_id

    # 加载
    cols = tl.arange(0, BLOCK)
    mask = cols < group_size
    x = tl.load(x_g_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    # 量化计算
    _absmax = tl.maximum(tl.max(tl.abs(x)), eps)
    scale_raw = _absmax * (1.0 / fp8_max)
    x_s = scale_raw
    x_q = tl.clamp(x / x_s, fp8_min, fp8_max).to(x_q_ptr.dtype.element_ty)

    # 写回（每次都用新指针，不叠加）
    tl.store(x_q_g_ptr + cols, x_q, mask=mask)
    tl.store(x_s_g_ptr, x_s)


def get_factor_pairs(N: int):
    n = abs(N)
    pairs = []
    for a in range(1, int(math.isqrt(n)) + 1):
        if n % a == 0:
            b = n // a
            pairs.append((a, b))

    # 🔥 排序：按 a 升序（从小到大）
    pairs.sort(key=lambda x: x[0])
    return pairs


def triton_per_token_group_quant_fp8(
    x: torch.Tensor,
    group_size: int,
    dtype: torch.dtype,
    use_autotune=None,
    eps: float = 1e-10,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = x.to(DEVICE)
    fp8_min, fp8_max = torch.finfo(dtype).min, torch.finfo(dtype).max
    x_q = torch.empty(x.shape, device=x.device, dtype=dtype)
    shape = x.shape[:-1] + (x.shape[-1] // group_size,)
    x_s = torch.empty(shape, device=x.device, dtype=torch.float32)

    BLOCK = triton.next_power_of_2(group_size)
    N = 1
    M = x.numel() // group_size

    _per_token_group_quant_fp8[(M,)](
        x,
        x_q,
        x_s,
        group_size,
        x.shape[-1],
        x.stride(0),
        eps,
        fp8_min=fp8_min,
        fp8_max=fp8_max,
        BLOCK=BLOCK,
        N=N,
    )

    return x_q, x_s
