import torch
import triton
import triton.language as tl

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "npu"
    if torch.npu.is_available()
    else "cpu"
)


@triton.jit
def addmm_kernel(
    # 数据指针
    y_ptr,
    x1_ptr,
    x2_ptr,
    bias_ptr,
    # 矩阵维度
    M,
    N,
    K,
    # 缩放系数
    alpha,
    beta,
    # 步长信息
    stride_x1_m,
    stride_x1_k,
    stride_x2_k,
    stride_x2_n,
    stride_y_m,
    stride_y_n,
    stride_bias_m,
    stride_bias_n,
    # 分块大小
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # ---------------------------
    # 1. 定位当前线程块的输出分块坐标
    # ---------------------------
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    # 分块索引
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # ---------------------------
    # 2. 初始化累加器
    # ---------------------------
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # ---------------------------
    # 3. K轴循环分块加载 + 矩阵乘累加
    # ---------------------------
    for k in range(0, K, BLOCK_K):
        current_k = k + offs_k
        # 加载 x1 [BLOCK_M, BLOCK_K]
        x1 = tl.load(
            x1_ptr + offs_m[:, None] * stride_x1_m + current_k[None, :] * stride_x1_k,
            mask=(offs_m[:, None] < M) & (current_k[None, :] < K),
            other=0.0,
        )
        # 加载 x2 [BLOCK_K, BLOCK_N]
        x2 = tl.load(
            x2_ptr + current_k[:, None] * stride_x2_k + offs_n[None, :] * stride_x2_n,
            mask=(current_k[:, None] < K) & (offs_n[None, :] < N),
            other=0.0,
        )
        # 矩阵乘累加
        acc += tl.dot(x1, x2)

    # ---------------------------
    # 4. 加载偏置
    # ---------------------------
    bias = tl.load(
        bias_ptr + offs_m[:, None] * stride_bias_m + offs_n[None, :] * stride_bias_n,
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
        other=0.0,
    )

    # ---------------------------
    # 5. 计算最终结果
    # ---------------------------
    y = alpha * acc + beta * bias

    # ---------------------------
    # 6. 写回输出
    # ---------------------------
    tl.store(
        y_ptr + offs_m[:, None] * stride_y_m + offs_n[None, :] * stride_y_n,
        y,
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


def triton_addmm(
    x1: torch.Tensor,
    x2: torch.Tensor,
    bias: torch.Tensor,
    alpha: float = 1.0,
    beta: float = 1.0,
    # 分块配置
    BLOCK_M=128,
    BLOCK_N=128,
    BLOCK_K=128,
) -> torch.Tensor:
    """
    Triton 实现的 addmm 算子
    计算公式：y = alpha * (x1 @ x2) + beta * bias

    参数：
        x1: [M, K] 输入矩阵
        x2: [K, N] 输入矩阵
        bias: [M, N] 偏置矩阵
        alpha: 矩阵乘缩放系数
        beta: 偏置缩放系数

    返回：
        y: [M, N] 输出矩阵
    """
    x1 = x1.to(DEVICE)
    x2 = x2.to(DEVICE)
    bias = bias.to(DEVICE)
    # 维度校验
    if x1.dim() != 2 or x2.dim() != 2 or bias.dim() != 2:
        raise ValueError("x1, x2, bias 必须是2维张量")

    M, K = x1.shape
    K2, N = x2.shape
    if K != K2:
        raise ValueError(f"x1的K={K}与x2的K={K2}不匹配")

    if bias.shape != (M, N):
        raise ValueError(f"bias shape 必须为 ({M}, {N})")

    # 输出张量
    y = torch.empty((M, N), device=x1.device, dtype=x1.dtype)

    # Grid 划分：对 M, N 切块
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))

    # 启动核函数
    addmm_kernel[grid](
        y_ptr=y,
        x1_ptr=x1,
        x2_ptr=x2,
        bias_ptr=bias,
        M=M,
        N=N,
        K=K,
        alpha=alpha,
        beta=beta,
        stride_x1_m=x1.stride(0),
        stride_x1_k=x1.stride(1),
        stride_x2_k=x2.stride(0),
        stride_x2_n=x2.stride(1),
        stride_y_m=y.stride(0),
        stride_y_n=y.stride(1),
        stride_bias_m=bias.stride(0),
        stride_bias_n=bias.stride(1),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
    )
    return y
