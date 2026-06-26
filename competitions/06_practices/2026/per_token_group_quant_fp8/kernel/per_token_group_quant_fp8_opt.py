# Copyright © 2026 Huawei Technologies Co., Ltd.
import math
import torch
import triton
import triton.language as tl
import triton.backends.ascend.runtime

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "npu"
    if torch.npu.is_available()
    else "cpu"
)


@triton.jit
def _per_token_group_quant_fp8(
    x_ptr,
    x_q_ptr,
    x_s_ptr,
    group_size,
    num_groups,
    y_num_columns,
    y_row_stride,
    eps,
    fp8_min: tl.constexpr,
    fp8_max: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    fp8_max_reciprocal: tl.constexpr = 1.0 / fp8_max
    global_start = tl.program_id(0) * N

    for iN in tl.range(0, N, BLOCK_N):
        g_id = global_start + iN + tl.arange(0, BLOCK_N)[:, None]

        x_g_ptr = x_ptr + (g_id * group_size)
        x_q_g_ptr = x_q_ptr + g_id * group_size

        cols = tl.arange(0, BLOCK_SIZE)
        mask0 = g_id < num_groups
        mask1 = (cols < group_size) & mask0
        x = tl.load(x_g_ptr + cols[None, :], mask=mask1, other=0.0)

        _absmax = tl.maximum(
            tl.max(tl.abs(x), 1, propagate_nan=True).reshape(BLOCK_N, 1), eps
        )
        x_s = _absmax * fp8_max_reciprocal
        x_q = tl.clamp(x / x_s, fp8_min, fp8_max).to(x_q_ptr.dtype.element_ty)

        tl.store(x_q_g_ptr + cols, x_q, mask=mask1)
        tl.store(x_s_ptr + g_id, x_s, mask=mask0)


@triton.autotune(
    configs=[
        triton.Config(
            {
                "N": 4,
                "BLOCK_N": 2,
            }
        ),
        triton.Config(
            {
                "N": 8,
                "BLOCK_N": 4,
            }
        ),
        triton.Config(
            {
                "N": 16,
                "BLOCK_N": 8,
            }
        ),
        triton.Config(
            {
                "N": 32,
                "BLOCK_N": 16,
            }
        ),
        triton.Config(
            {
                "N": 64,
                "BLOCK_N": 32,
            }
        ),
        triton.Config(
            {
                "N": 128,
                "BLOCK_N": 32,
            }
        ),
        triton.Config(
            {
                "N": 256,
                "BLOCK_N": 32,
            }
        ),
        triton.Config(
            {
                "N": 256,
                "BLOCK_N": 64,
            }
        ),
        triton.Config(
            {
                "N": 512,
                "BLOCK_N": 32,
            }
        ),
        triton.Config(
            {
                "N": 512,
                "BLOCK_N": 64,
            }
        ),
    ],
    key=["group_size", "num_groups"],
)
@triton.jit
def _per_token_group_quant_fp8_autotune(
    x_ptr,
    x_q_ptr,
    x_s_ptr,
    group_size,
    num_groups,
    y_num_columns,
    y_row_stride,
    eps,
    fp8_min: tl.constexpr,
    fp8_max: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    fp8_max_reciprocal: tl.constexpr = 1.0 / fp8_max
    global_start = tl.program_id(0) * N

    for iN in tl.range(0, N, BLOCK_N):
        g_id = global_start + iN + tl.arange(0, BLOCK_N)[:, None]

        x_g_ptr = x_ptr + (g_id * group_size)
        x_q_g_ptr = x_q_ptr + g_id * group_size

        cols = tl.arange(0, BLOCK_SIZE)
        mask0 = g_id < num_groups
        mask1 = (cols < group_size) & mask0
        x = tl.load(x_g_ptr + cols[None, :], mask=mask1, other=0.0)

        _absmax = tl.maximum(
            tl.max(tl.abs(x), 1, propagate_nan=True).reshape(BLOCK_N, 1), eps
        )
        x_s = _absmax * fp8_max_reciprocal
        x_q = tl.clamp(x / x_s, fp8_min, fp8_max).to(x_q_ptr.dtype.element_ty)

        tl.store(x_q_g_ptr + cols, x_q, mask=mask1)
        tl.store(x_s_ptr + g_id, x_s, mask=mask0)


def triton_per_token_group_quant_fp8(
    x: torch.Tensor,
    group_size: int,
    dtype: torch.dtype,
    use_autotune=None,
    eps: float = 1e-10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    per token float8 quant.

    Args:
        x (torch.Tensor): ND input, float32 or float16.
        group_size (torch.Tensor): ND gather indices tensor
        dtype : float8_e5m2, float8_e4m3

    Returns:
        x_q: ND torch.Tensor: quantized output tensor
        x_s: per token scale
    """
    assert x.shape[-1] % group_size == 0, (
        f"the last dimension of `x` {x.shape[-1]} must be divisible "
        f"by `group_size` {group_size}"
    )
    assert x.stride(-1) == 1, "`x` must be contiguous on the last dimension"

    x = x.to(DEVICE)
    fp8_min = torch.finfo(dtype).min
    fp8_max = torch.finfo(dtype).max

    # 输出tensor分配
    x_q = torch.empty(x.shape, device=x.device, dtype=dtype)
    shape = x.shape[:-1] + (x.shape[-1] // group_size,)
    x_s = torch.empty(shape, device=x.device, dtype=torch.float32)

    num_groups = x.numel() // group_size

    # Grid 配置（NPU自动获取VectorCore数量）
    if DEVICE == "cuda":
        block_size = triton.next_power_of_2(group_size)
        N = 1
        if use_autotune:
            grid = lambda meta: (triton.cdiv(num_groups, meta["N"]),)
        else:
            grid = (num_groups,)
            BLOCK_N = 512
    else:
        block_size = group_size
        import triton.runtime.driver as driver

        device_idx = torch.npu.current_device()
        core_num = driver.active.utils.get_device_properties(device_idx)[
            "num_vectorcore"
        ]
        if use_autotune:
            grid = lambda meta: (triton.cdiv(num_groups, meta["N"]),)
        else:
            dtype_bytes = torch.empty((), dtype=dtype).itemsize
            ub_size = 256000
            num_groups_ub = min(
                32,
                triton.next_power_of_2(ub_size // (group_size * dtype_bytes) // 2) // 2,
            )
            need_core_num = (num_groups + num_groups_ub - 1) // num_groups_ub
            used_core_num = max(4, min(core_num, need_core_num))

            grid = (used_core_num,)
            N = (num_groups + used_core_num - 1) // used_core_num

            BLOCK_N = num_groups_ub

    # 启动kernel
    if use_autotune:
        _per_token_group_quant_fp8_autotune[grid](
            x,
            x_q,
            x_s,
            group_size,
            num_groups,
            x.shape[1],
            x.stride(0),
            eps,
            fp8_min,
            fp8_max,
            block_size,
        )
    else:
        _per_token_group_quant_fp8[grid](
            x,
            x_q,
            x_s,
            group_size,
            num_groups,
            x.shape[1],
            x.stride(0),
            eps,
            fp8_min,
            fp8_max,
            block_size,
            N,
            BLOCK_N,
        )

    return x_q, x_s
