import torch
import triton
import triton.language as tl
import triton.language.extra.cann.extension as extension
import triton.backends.ascend.runtime

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "npu"
    if torch.npu.is_available()
    else "cpu"
)


# N维度数据复用
@triton.jit
def addmm_kernel_no_autotune(
    y_ptr,
    x1_ptr,
    x2_ptr,
    bias_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    alpha,
    beta,
    stride_x1_m,
    stride_x1_k,
    stride_x2_k,
    stride_x2_n,
    stride_y_m,
    stride_y_n,
    stride_bias_m,
    stride_bias_n,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    total_pid = tl.num_programs(0)
    current_pid = tl.program_id(0)

    total_m_blocks = tl.cdiv(M, BLOCK_M)
    total_n_blocks = tl.cdiv(N, BLOCK_N)
    total_output_blocks = total_m_blocks * total_n_blocks

    tl.static_print("BLOCK_MNK:", BLOCK_M, BLOCK_N, BLOCK_K)
    tl.device_print("total_pid:", total_pid)
    tl.device_print("current_pid:", current_pid)

    # 遍历当前core负责的所有输出块
    for block_idx in tl.range(current_pid, total_output_blocks, total_pid):
        pid_m = block_idx // total_n_blocks
        pid_n = block_idx % total_n_blocks

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n_base = pid_n * BLOCK_N
        offs_n = offs_n_base + tl.arange(0, BLOCK_N)

        mask_m = offs_m < M
        mask_n = offs_n < N
        mask_out = mask_m[:, None] & mask_n[None, :]

        # 1. 预加载当前N分块完整X2[K, BLOCK_N]，本块全程复用
        offs_k_full = tl.arange(0, K)
        mask_k_full = offs_k_full < K
        x2_blk = tl.load(
            x2_ptr + offs_k_full[:, None] * stride_x2_k + offs_n[None, :] * stride_x2_n,
            mask=mask_k_full[:, None] & mask_n[None, :],
            other=0.0,
        )
        tl.device_print("x2_blk", x2_blk)

        # 累加器固定fp32，规避 tl.dtype(x1_ptr) 作为静态参数报错
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        # K分块循环，复用已加载的x2_blk
        for k_start in tl.range(0, K, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            mask_k = offs_k < K

            # 加载X1小块 [BLOCK_M, BLOCK_K]
            x1_blk = tl.load(
                x1_ptr + offs_m[:, None] * stride_x1_m + offs_k[None, :] * stride_x1_k,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            tl.device_print("x1_blk", x1_blk)

            # 从预加载的整块X2中截取当前K切片复用
            x2_k_slice = extension.extract_slice(
                x2_blk, (k_start, 0), (BLOCK_K, BLOCK_N), (1, 1)
            )

            acc += tl.dot(x1_blk, x2_k_slice)
            tl.device_print("x2_k_slice", x2_k_slice)

        # 加载bias块
        bias_blk = tl.load(
            bias_ptr
            + offs_m[:, None] * stride_bias_m
            + offs_n[None, :] * stride_bias_n,
            mask=mask_out,
            other=0.0,
        )

        # addmm融合计算
        out_blk = alpha * acc + beta * bias_blk

        tl.device_print("acc", acc)
        tl.device_print("bias", bias_blk)
        tl.device_print("out_blk", out_blk)

        tl.store(
            y_ptr + offs_m[:, None] * stride_y_m + offs_n[None, :] * stride_y_n,
            out_blk,
            mask=mask_out,
        )


@triton.autotune(
    configs=[
        # large shape
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 256}),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 512}),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 256}),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 256}),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 512}),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 512}),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 256}),
        triton.Config({"BLOCK_M": 256, "BLOCK_N": 128, "BLOCK_K": 256}),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 512}),
        triton.Config({"BLOCK_M": 256, "BLOCK_N": 128, "BLOCK_K": 512}),
        # middle shape
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 128}),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 128}),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 128}),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 256}),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 512}),
        # small shape
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 32, "BLOCK_K": 32}),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 32, "BLOCK_K": 64}),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 32, "BLOCK_K": 128}),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 64}),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 32, "BLOCK_K": 64}),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 128}),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 32, "BLOCK_K": 128}),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64}),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def addmm_kernel_autotune(
    y_ptr,
    x1_ptr,
    x2_ptr,
    bias_ptr,
    M,
    N,
    K,
    alpha,
    beta,
    stride_x1_m,
    stride_x1_k,
    stride_x2_k,
    stride_x2_n,
    stride_y_m,
    stride_y_n,
    stride_bias_m,
    stride_bias_n,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    total_pid = tl.num_programs(0)  # AI Core number
    current_pid = tl.program_id(0)  # core ID

    # M & N dim split to (m_block, n_block)
    total_m_blocks = tl.cdiv(M, BLOCK_M)
    total_n_blocks = tl.cdiv(N, BLOCK_N)
    total_output_blocks = total_m_blocks * total_n_blocks

    for block_idx in range(current_pid, total_output_blocks, total_pid):
        # block_idx convert to 2D (pid_m, pid_n)
        pid_m = block_idx // total_n_blocks
        pid_n = block_idx % total_n_blocks

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        mask_m = offs_m < M
        mask_n = offs_n < N
        mask_out = mask_m[:, None] & mask_n[None, :]

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.dtype(x1_ptr))

        # K block loop
        for k in range(0, K, BLOCK_K):
            current_k = k + offs_k
            mask_k = current_k < K

            # load x1 block [BLOCK_M, BLOCK_K]
            x1 = tl.load(
                x1_ptr
                + offs_m[:, None] * stride_x1_m
                + current_k[None, :] * stride_x1_k,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )

            # load x2 block [BLOCK_K, BLOCK_N]
            x2 = tl.load(
                x2_ptr
                + current_k[:, None] * stride_x2_k
                + offs_n[None, :] * stride_x2_n,
                mask=mask_k[:, None] & mask_n[None, :],
                other=0.0,
            )

            acc += tl.dot(x1, x2)

        bias = tl.load(
            bias_ptr
            + offs_m[:, None] * stride_bias_m
            + offs_n[None, :] * stride_bias_n,
            mask=mask_out,
            other=0.0,
        )

        y = alpha * acc + beta * bias

        tl.store(
            y_ptr + offs_m[:, None] * stride_y_m + offs_n[None, :] * stride_y_n,
            y,
            mask=mask_out,
        )


def triton_addmm(
    x1: torch.Tensor,
    x2: torch.Tensor,
    bias: torch.Tensor,
    alpha: float = 1.0,
    beta: float = 1.0,
    BLOCK_M=None,
    BLOCK_N=None,
    BLOCK_K=None,
) -> torch.Tensor:
    x1 = x1.to(DEVICE)
    x2 = x2.to(DEVICE)
    bias = bias.to(DEVICE)

    if x1.dim() != 2 or x2.dim() != 2 or bias.dim() != 2:
        raise ValueError("x1, x2, bias 必须是2维张量")

    M, K = x1.shape
    K2, N = x2.shape
    if K != K2:
        raise ValueError(f"x1的K={K}与x2的K={K2}不匹配")
    if bias.shape != (M, N):
        raise ValueError(f"bias shape 必须为 ({M}, {N})")

    y = torch.empty((M, N), device=x1.device, dtype=x1.dtype)

    if DEVICE == "npu":
        import triton.runtime.driver as driver

        device = torch.npu.current_device()
        aicore_num = driver.active.utils.get_device_properties(device)["num_aicore"]
        grid = lambda meta: (
            M_num := triton.cdiv(M, meta["BLOCK_M"]),
            N_num := triton.cdiv(
                N,
                meta["BLOCK_N"],
            ),
            (N_num * M_num,) if M_num * N_num < aicore_num / 2 else (aicore_num,),
        )[-1]
    else:
        grid = lambda meta: (
            triton.cdiv(N, meta["BLOCK_N"], triton.cdiv(M, meta["BLOCK_M"]))
        )

    USE_AUTOTUNE = BLOCK_M is None or BLOCK_N is None or BLOCK_K is None
    if USE_AUTOTUNE:
        addmm_kernel_autotune[grid](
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
        )
    else:
        addmm_kernel_no_autotune[grid](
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
