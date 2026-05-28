import torch
import triton
import triton.language as tl


@triton.jit
def _linear_attn_decode_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    kv_cache_ptr,
    slope_rate,
    slot_idx,
    output_ptr,
    D: tl.constexpr,
    qkv_b_stride,
    qkv_h_stride,
    cache_b_stride,
    cache_h_stride,
    cache_d0_stride,
    cache_d1_stride,
    BLOCK_SIZE: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)

    slot_id = tl.load(slot_idx + pid_b).to(tl.int64)
    if slot_id == -1:
        return

    decay = tl.exp(-tl.load(slope_rate + pid_h))
    qkv_base = pid_b * qkv_b_stride + pid_h * qkv_h_stride

    # 全维度偏移掩码
    d_offs = tl.arange(0, D)
    d_mask = d_offs < D

    # ----------------- 小 D 或 BLOCK_SIZE 覆盖全 D：直接计算（原版逻辑） -----------------
    if BLOCK_SIZE >= D:
        # 加载完整 Q, K, V
        q = tl.load(q_ptr + qkv_base + d_offs, mask=d_mask, other=0.0)
        k = tl.load(k_ptr + qkv_base + d_offs, mask=d_mask, other=0.0)
        v = tl.load(v_ptr + qkv_base + d_offs, mask=d_mask, other=0.0)

        kv_outer = k[:, None] * v[None, :]
        kv_mask = d_mask[:, None] & d_mask[None, :]

        cache_offset = (
            slot_id * cache_b_stride
            + pid_h * cache_h_stride
            + d_offs[:, None] * cache_d0_stride
            + d_offs[None, :] * cache_d1_stride
        )
        kv_old = tl.load(kv_cache_ptr + cache_offset, mask=kv_mask, other=0.0)
        kv_new = kv_outer + decay * kv_old

        # 计算输出
        output = tl.sum(q[:, None].to(tl.float32) * kv_new, axis=0)

        tl.store(kv_cache_ptr + cache_offset, kv_new, mask=kv_mask)
        tl.store(output_ptr + qkv_base + d_offs, output, mask=d_mask)

    # ----------------- 大 D：仅按列分块，避免累加器 -----------------
    else:
        # 一次加载完整的行向量 Q, K（D 长度）
        q = tl.load(q_ptr + qkv_base + d_offs, mask=d_mask, other=0.0)
        k = tl.load(k_ptr + qkv_base + d_offs, mask=d_mask, other=0.0)

        for col_start in range(0, D, BLOCK_SIZE):
            col_offs = col_start + tl.arange(0, BLOCK_SIZE)
            col_mask = col_offs < D

            # 加载当前列块的 V
            v_block = tl.load(v_ptr + qkv_base + col_offs, mask=col_mask, other=0.0)

            # 计算外积块 [D, BLOCK_SIZE]
            outer_block = k[:, None] * v_block[None, :]

            # 加载 cache 对应列块（行全量）
            cache_block_off = (
                slot_id * cache_b_stride
                + pid_h * cache_h_stride
                + d_offs[:, None] * cache_d0_stride  # 所有行
                + col_offs[None, :] * cache_d1_stride  # 当前列块
            )
            cache_mask = d_mask[:, None] & col_mask[None, :]
            kv_old_block = tl.load(
                kv_cache_ptr + cache_block_off, mask=cache_mask, other=0.0
            )

            # 更新 cache
            kv_new_block = outer_block + decay * kv_old_block
            tl.store(kv_cache_ptr + cache_block_off, kv_new_block, mask=cache_mask)

            # 输出当前列块的贡献（无需累加，直接写入对应列）
            contrib = tl.sum(
                q[:, None].to(tl.float32) * kv_new_block.to(tl.float32), axis=0
            )
            # contrib 形状 (BLOCK_SIZE,)
            tl.store(
                output_ptr + qkv_base + col_offs,
                contrib.to(v_block.dtype),
                mask=col_mask,
            )


def launch_linear_attn_decode_kernel(input_data):
    B = input_data["q_ptr"].shape[0]
    H = input_data["q_ptr"].shape[1]
    D = input_data["D"]

    # 最大允许的元素数，确保 UB 不溢出 (假设 float32，128*64*4 = 32KB)
    MAX_ELEMENTS = 128 * 64  # 8192
    if D <= 64:
        input_data["BLOCK_SIZE"] = D
    else:
        # 计算满足 D * BLOCK_SIZE <= MAX_ELEMENTS 的最大 BLOCK_SIZE，且不超过 64
        max_block = min(64, MAX_ELEMENTS // D)
        if max_block == 0:
            max_block = 1  # 极端情况兜底
        input_data["BLOCK_SIZE"] = max_block

    _linear_attn_decode_kernel[(B, H)](**input_data)
