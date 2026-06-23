from typing import Optional, Tuple

import torch
import triton
import triton.language as tl


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch, "npu") and torch.npu.is_available():
        return "npu"
    return "cpu"


def _num_vector_cores(device) -> Optional[int]:
    """NPU 上返回物理 Vector 核数；非 NPU 或查询失败返回 None。

    按《Triton-Ascend 算子开发指南》建议，分核数固定为物理核数、核内跨步循环处理多行，
    避免 grid 远大于物理核数时的反复核启动/初始化开销。
    """
    if getattr(device, "type", None) != "npu":
        return None
    try:
        import triton.runtime.driver as driver

        idx = device.index if device.index is not None else 0
        props = driver.active.utils.get_device_properties(idx)
        return int(props["num_vectorcore"])
    except Exception:
        return None


# 支持的 FP8 量化格式及其最大可表示幅值（torch.finfo 自动给出，无需写死)
#   torch.float8_e4m3fn -> 448.0   （指数 4 / 尾数 3，精度高、范围小）
#   torch.float8_e5m2   -> 57344.0 （指数 5 / 尾数 2，范围大、精度低）
QUANT_FORMATS = {
    "e4m3": torch.float8_e4m3fn,
    "e5m2": torch.float8_e5m2,
}
DEFAULT_QUANT_DTYPE = torch.float8_e4m3fn


def resolve_quant_spec(
    quant_dtype=None,
    quant_max: Optional[float] = None,
) -> Tuple[torch.dtype, float]:
    """解析量化输出 dtype 与其最大可表示幅值 quant_max。

    quant_dtype 可传：
      - None                  -> 默认 e4m3fn
      - "e4m3" / "e5m2"       -> 对应 torch fp8 dtype
      - torch.float8_e4m3fn / torch.float8_e5m2
    quant_max 为 None 时按 dtype 自动取（torch.finfo(dtype).max）。
    """
    if quant_dtype is None:
        quant_dtype = DEFAULT_QUANT_DTYPE
    elif isinstance(quant_dtype, str):
        if quant_dtype not in QUANT_FORMATS:
            raise ValueError(f"未知量化格式 {quant_dtype!r}，可选 {list(QUANT_FORMATS)}")
        quant_dtype = QUANT_FORMATS[quant_dtype]
    if quant_max is None:
        quant_max = torch.finfo(quant_dtype).max
    return quant_dtype, float(quant_max)


@triton.jit
def _add_rms_norm_dynamic_quant_kernel(
    x1_ptr,  # [M, N] 输入 1（残差）
    x2_ptr,  # [M, N] 输入 2（子层输出）
    gamma_ptr,  # [N]    RMSNorm 权重
    smooth_ptr,  # [N]    smooth_scale（HAS_SMOOTH=False 时不解引用）
    y_quant_ptr,  # [M, N] FP8 量化输出（element_ty = 量化 dtype）
    out_scale_ptr,  # [M]    per-token 动态 scale (fp32)
    x_add_ptr,  # [M, N] 可选：x1+x2 残差结果（STORE_ADD=False 时不解引用）
    stride,  # 行步长（= N，ND 连续）
    M,  # 行数（展平后的 token 数）
    N,  # 特征维度
    eps,  # 数值稳定项
    QMAX: tl.constexpr,  # 量化格式最大幅值
    HAS_SMOOTH: tl.constexpr,  # 是否乘 smooth_scale
    STORE_ADD: tl.constexpr,  # 是否写回 x1+x2
    BLOCK_SIZE: tl.constexpr,  # >= N，单 block 装下整行
):
    pid = tl.program_id(0)
    num_core = tl.num_programs(0)  # 固定 = 物理 Vector 核数
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    # gamma / smooth 与行无关：提到行循环外，每个核只从 GM 载一次，供本核所有行复用
    gamma = tl.load(gamma_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_SMOOTH:
        smooth = tl.load(smooth_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    # 跨步分配：核 pid 处理 row = pid, pid+num_core, pid+2*num_core, ...
    for row in range(pid, M, num_core):
        row_off = row * stride
        x1 = tl.load(x1_ptr + row_off + cols, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(x2_ptr + row_off + cols, mask=mask, other=0.0).to(tl.float32)
        x = x1 + x2

        if STORE_ADD:
            tl.store(
                x_add_ptr + row_off + cols, x.to(x_add_ptr.dtype.element_ty), mask=mask
            )

        # RMSNorm：被 mask 的 lane x=0，不污染平方和
        sq_mean = tl.sum(x * x, axis=0) / N
        rstd = tl.rsqrt(sq_mean + eps)
        y = x * rstd * gamma

        # DynamicQuant：被除数统一为 t（无 smooth 时 t=y）
        if HAS_SMOOTH:
            t = y * smooth
        else:
            t = y

        amax = tl.max(tl.abs(t), axis=0)  # 被 mask 的 lane t=0，不影响 max
        out_scale = amax / QMAX
        tl.store(out_scale_ptr + row, out_scale)

        # 全零行 amax=0 → out_scale=0，用安全除数避免 nan/inf（t 也为 0，结果仍是 0）
        safe_scale = tl.where(out_scale == 0.0, 1.0, out_scale)
        q = t / safe_scale
        tl.store(
            y_quant_ptr + row_off + cols, q.to(y_quant_ptr.dtype.element_ty), mask=mask
        )


def add_rms_norm_dynamic_quant(
    x1: torch.Tensor,
    x2: torch.Tensor,
    gamma: torch.Tensor,
    eps: float = 1e-6,
    smooth_scale: Optional[torch.Tensor] = None,
    quant_dtype=None,
    quant_max: Optional[float] = None,
    return_add: bool = False,
):
    """Add + RMSNorm + DynamicQuant（FP8）融合算子。

    流程:
        x = x1 + x2
        y = x * rsqrt(mean(x^2) + eps) * gamma
        t = y * smooth_scale            (无 smooth_scale 时 t = y)
        out_scale = row_max(|t|) / quant_max
        y_quant = to_fp8(t / out_scale)

    Args:
        x1, x2: 形状 [..., N]，dtype ∈ {float16, bfloat16}，二者一致
        gamma:  形状 [N]
        eps:    数值稳定项，默认 1e-6（对齐 CANN）
        smooth_scale: 可选，形状 [N]
        quant_dtype:  量化输出格式：None(默认 e4m3) / "e4m3" / "e5m2" / torch fp8 dtype
        quant_max:    量化格式最大幅值，None 时按 dtype 自动取（torch.finfo(dtype).max）
        return_add:   是否额外返回 x1+x2 残差结果

    Returns:
        y_quant:   形状与 x1 相同，dtype = quant_dtype
        out_scale: 形状 x1.shape[:-1]，dtype = float32
        (可选) x_add: return_add=True 时返回，形状/类型与 x1 相同
    """
    assert x1.dtype in (
        torch.float16,
        torch.bfloat16,
    ), f"输入仅支持 float16 / bfloat16，收到 {x1.dtype}"
    assert x1.shape == x2.shape, f"x1/x2 shape 不一致: {x1.shape} vs {x2.shape}"
    assert x1.dtype == x2.dtype, f"x1/x2 dtype 不一致: {x1.dtype} vs {x2.dtype}"
    assert (
        gamma.dtype == x1.dtype
    ), f"gamma dtype 必须与 x1 一致: {gamma.dtype} vs {x1.dtype}"
    assert gamma.shape[-1] == x1.shape[-1], "gamma 长度必须等于 x1 最后一维"
    assert gamma.numel() == x1.shape[-1], "gamma 必须为 1D，长度 = N"

    q_dtype, q_max = resolve_quant_spec(quant_dtype, quant_max)

    out_shape = x1.shape
    x1_2d = x1.reshape(-1, x1.shape[-1])
    x2_2d = x2.reshape(-1, x1.shape[-1])
    M, N = x1_2d.shape

    MAX_FUSED_SIZE = 65536 // x1.element_size()
    BLOCK_SIZE = min(MAX_FUSED_SIZE, triton.next_power_of_2(N))
    if N > BLOCK_SIZE:
        raise RuntimeError(f"特征维 N={N} 超过单 block 上限 {BLOCK_SIZE}（受 UB 限制）。")
    num_warps = min(max(BLOCK_SIZE // 256, 1), 8)

    # 分核：NPU 上固定为物理 Vector 核数，核内跨步循环处理多行（指南推荐）；
    # 非 NPU（GPU/CPU）退回每行一个 program。最多不超过行数 M。
    nc = _num_vector_cores(x1.device)
    grid_size = min(nc, M) if nc else M
    grid = (grid_size,)

    y_quant = torch.empty((M, N), dtype=q_dtype, device=x1.device)
    out_scale = torch.empty((M,), dtype=torch.float32, device=x1.device)

    has_smooth = smooth_scale is not None
    smooth_arg = smooth_scale if has_smooth else x1_2d  # dummy，kernel 内由常量保护
    if has_smooth:
        assert smooth_scale.numel() == N, "smooth_scale 长度必须等于 N"
        assert smooth_scale.dtype == x1.dtype, "smooth_scale dtype 必须与 x1 一致"

    x_add = (
        torch.empty((M, N), dtype=x1.dtype, device=x1.device) if return_add else x1_2d
    )

    _add_rms_norm_dynamic_quant_kernel[grid](
        x1_2d,
        x2_2d,
        gamma,
        smooth_arg,
        y_quant,
        out_scale,
        x_add,
        x1_2d.stride(0),
        M,
        N,
        eps,
        QMAX=q_max,
        HAS_SMOOTH=has_smooth,
        STORE_ADD=return_add,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps,
        num_ctas=1,
    )

    y_quant = y_quant.reshape(out_shape)
    out_scale = out_scale.reshape(out_shape[:-1])
    if return_add:
        return y_quant, out_scale, x_add.reshape(out_shape)
    return y_quant, out_scale


if __name__ == "__main__":
    device = get_device()
    M, N = 4, 16
    x1 = torch.randn(M, N, dtype=torch.float16, device=device)
    x2 = torch.randn(M, N, dtype=torch.float16, device=device)
    gamma = torch.ones(N, dtype=torch.float16, device=device)
    for fmt in ("e4m3", "e5m2"):
        yq, scale = add_rms_norm_dynamic_quant(x1, x2, gamma, quant_dtype=fmt)
        print(
            f"[{fmt}] y_quant dtype: {yq.dtype} shape: {yq.shape} scale[0]: {scale[0].item():.4e}"
        )
