import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        # 小 shape 配置：BLOCK_C=64 更匹配小数据规模
        triton.Config(
            {
                "BLOCK_R": 64,
                "BLOCK_C": 64,
                "multibuffer": True,
                "tile_mix_cube_loop": 2,
                "tile_mix_vector_loop": 2,
            }
        ),
        # 大 shape 配置：BLOCK_C=128 + multibuffer 提升吞吐
        triton.Config(
            {
                "BLOCK_R": 64,
                "BLOCK_C": 128,
                "multibuffer": True,
                "tile_mix_cube_loop": 2,
                "tile_mix_vector_loop": 2,
            }
        ),
    ],
    key=["N", "S", "H"],
)
@triton.jit
def diffusion_attention_fwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    o_ptr,
    lse_ptr,
    mask_ptr,
    scale: tl.constexpr,
    NUM_GROUP: tl.constexpr,
    B: tl.constexpr,
    N: tl.constexpr,
    S: tl.constexpr,
    H: tl.constexpr,
    stride_q_b,
    stride_q_n,
    stride_q_s,
    stride_q_h,
    stride_k_b,
    stride_k_n,
    stride_k_s,
    stride_k_h,
    stride_v_b,
    stride_v_n,
    stride_v_s,
    stride_v_h,
    stride_mask_s,
    stride_mask_c,
    stride_lse_b,
    stride_lse_n,
    stride_lse_s,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # 3D grid: (B, N, num_r) — 每个 program 处理一个 (batch, head, row block)
    # 使用 make_block_ptr 替代手动指针算术，提升代码可读性和编译器优化空间
    idx_b = tl.program_id(axis=0)
    idx_n = tl.program_id(axis=1)
    idx_r = tl.program_id(axis=2)

    num_c: tl.constexpr = (S + BLOCK_C - 1) // BLOCK_C
    GROUP_SIZE = N // NUM_GROUP

    offs_h = tl.arange(0, H)

    # 使用 make_block_ptr 加载 Query block [BLOCK_R, H] 并转换为 fp32
    q_blk = tl.make_block_ptr(
        base=q_ptr + idx_b * stride_q_b + idx_n * stride_q_n,
        shape=(S, H),
        strides=(stride_q_s, stride_q_h),
        offsets=(idx_r * BLOCK_R, 0),
        block_shape=(BLOCK_R, H),
        order=(1, 0),
    )
    block_q = tl.load(q_blk, boundary_check=(0, 1))

    # 初始化 online softmax 累加器（全 fp32）
    block_o = tl.zeros((BLOCK_R, H), dtype=tl.float32)
    block_l = tl.zeros((BLOCK_R,), dtype=tl.float32)
    block_m = tl.full((BLOCK_R,), -1e6, dtype=tl.float32)

    kv_head = idx_n // GROUP_SIZE

    # 必须使用 tl.static_range 强制编译期循环展开
    # Ascend 上 tl.dot 在运行时 for 循环中会产生错误结果（编译器 bug）
    for idx_c in tl.static_range(0, num_c):
        offs_c = idx_c * BLOCK_C + tl.arange(0, BLOCK_C)

        # 加载 K 为 [BLOCK_C, H]（连续）然后在寄存器中转置
        # Ascend 上 tl.dot 第二个输入使用非连续索引加载会产生错误结果
        ptr_k = (
            k_ptr
            + idx_b * stride_k_b
            + kv_head * stride_k_n
            + offs_c[:, None] * stride_k_s
            + offs_h[None, :] * stride_k_h
        )
        mask_k = (offs_c[:, None] < S) & (offs_h[None, :] < H)
        block_k = tl.load(ptr_k, mask=mask_k, other=0.0)
        block_k_t = tl.trans(block_k)  # [H, BLOCK_C]

        # 计算 attention scores [BLOCK_R, BLOCK_C]（fp32）
        block_s = tl.dot(block_q, block_k_t) * scale

        # 使用 make_block_ptr 加载 mask
        mask_blk = tl.make_block_ptr(
            base=mask_ptr,
            shape=(S, S),
            strides=(stride_mask_s, stride_mask_c),
            offsets=(idx_r * BLOCK_R, idx_c * BLOCK_C),
            block_shape=(BLOCK_R, BLOCK_C),
            order=(1, 0),
        )
        mask_block = tl.load(mask_blk, boundary_check=(0, 1))
        block_s = tl.where(mask_block > 0.0, block_s, -1e6)

        # Online softmax 更新
        block_m_new = tl.maximum(block_m, tl.max(block_s, axis=1))
        block_p = tl.exp(block_s - block_m_new[:, None])
        block_l_new = tl.exp(block_m - block_m_new) * block_l + tl.sum(block_p, axis=1)

        # 使用 make_block_ptr 加载 V block
        v_blk = tl.make_block_ptr(
            base=v_ptr + idx_b * stride_v_b + kv_head * stride_v_n,
            shape=(S, H),
            strides=(stride_v_s, stride_v_h),
            offsets=(idx_c * BLOCK_C, 0),
            block_shape=(BLOCK_C, H),
            order=(1, 0),
        )
        block_v = tl.load(v_blk, boundary_check=(0, 1))

        # 更新输出累加器（fp32 dot）
        alpha = tl.exp(block_m - block_m_new)
        block_o = alpha[:, None] * block_o + tl.dot(block_p, block_v)

        block_m = block_m_new
        block_l = block_l_new

    # 归一化输出
    block_o = block_o / block_l[:, None]
    block_lse = tl.log(block_l) + block_m

    # 使用 make_block_ptr 存储 fp32 输出
    o_blk = tl.make_block_ptr(
        base=o_ptr + idx_b * stride_q_b + idx_n * stride_q_n,
        shape=(S, H),
        strides=(stride_q_s, stride_q_h),
        offsets=(idx_r * BLOCK_R, 0),
        block_shape=(BLOCK_R, H),
        order=(1, 0),
    )
    tl.store(o_blk, block_o, boundary_check=(0, 1))

    # lse 是 1D 的，使用手动存储
    offs_r = idx_r * BLOCK_R + tl.arange(0, BLOCK_R)
    ptr_lse = (
        lse_ptr + idx_b * stride_lse_b + idx_n * stride_lse_n + offs_r * stride_lse_s
    )
    mask_lse = offs_r < S
    tl.store(ptr_lse, block_lse, mask=mask_lse)


def diffusion_attention_fwd(
    query: torch.Tensor,  # [B, N, S, H] float32
    key: torch.Tensor,  # [B, N_kv, S, H] float32
    value: torch.Tensor,  # [B, N_kv, S, H] float32
    mask: torch.Tensor,  # [S, S] bool
    scale: float = 1.0,
    enable_gqa: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Diffusion Attention 前向算子（Flash Attention 在线 Softmax）。

    Args:
        query:  [B, N, S, H] float32
        key:    [B, N_kv, S, H] float32
        value:  [B, N_kv, S, H] float32
        mask:   [S, S] bool
        scale:  QK^T 的缩放因子，默认 1.0
        enable_gqa: 是否启用 Grouped Query Attention，默认 False

    Returns:
        output: [B, N, S, H] float32
        lse:    [B, N, S] float32
    """
    assert len(query.shape) == 4 and len(key.shape) == 4 and len(value.shape) == 4
    assert (
        len(mask.shape) == 2
        and mask.dtype == torch.bool
        and mask.shape[0] == mask.shape[1]
    )

    if enable_gqa:
        assert key.shape[1] == value.shape[1] and query.shape[1] % key.shape[1] == 0
    else:
        assert query.shape[1] == key.shape[1] and query.shape[1] == value.shape[1]
    assert (
        query.shape[2] == key.shape[2]
        and key.shape[2] == value.shape[2]
        and query.shape[2] == mask.shape[0]
    )
    assert (
        query.shape[3] == key.shape[3]
        and key.shape[3] == value.shape[3]
        and query.shape[3] in {64, 128}
    )

    B, N, S, H = query.shape
    NUM_GROUP = key.shape[1]

    mask_float = mask.to(torch.float32)

    output = torch.empty_like(query)
    lse = torch.zeros((B, N, S), device=query.device, dtype=torch.float32)

    grid = lambda meta: (B, N, triton.cdiv(S, meta["BLOCK_R"]))

    diffusion_attention_fwd_kernel[grid](
        query,
        key,
        value,
        output,
        lse,
        mask_float,
        scale,
        NUM_GROUP,
        B,
        N,
        S,
        H,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        query.stride(3),
        key.stride(0),
        key.stride(1),
        key.stride(2),
        key.stride(3),
        value.stride(0),
        value.stride(1),
        value.stride(2),
        value.stride(3),
        mask_float.stride(0),
        mask_float.stride(1),
        lse.stride(0),
        lse.stride(1),
        lse.stride(2),
    )
    return output, lse
