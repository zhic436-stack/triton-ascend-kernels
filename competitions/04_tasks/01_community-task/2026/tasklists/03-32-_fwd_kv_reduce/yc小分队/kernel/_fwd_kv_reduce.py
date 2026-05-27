import torch
import triton
import triton.language as tl


@triton.jit
def _fwd_kv_reduce(
    S,
    KV,
    KV_HISTORY,
    b: tl.constexpr,
    h: tl.constexpr,
    n,
    d: tl.constexpr,
    e: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_BLOCK: tl.constexpr,
    D_FBLOCK: tl.constexpr,
    E_FBLOCK: tl.constexpr,
):
    off_bh = tl.program_id(0)
    off_h = off_bh % h

    for i_d in range(0, d, D_FBLOCK):
        d_idx = i_d + tl.arange(0, D_FBLOCK)
        mask_d = d_idx < d
        for i_e in range(0, e, E_FBLOCK):
            e_idx = i_e + tl.arange(0, E_FBLOCK)
            mask_e = e_idx < e
            mask = mask_d[:, None] & mask_e[None, :]

            kv_offset = off_bh * NUM_BLOCK * d * e
            KV_block_ptr = KV + kv_offset + d_idx[:, None] * e + e_idx[None, :]

            kv_history_offset = off_bh * d * e
            KV_HISTORY_block_ptr = (
                KV_HISTORY + kv_history_offset + d_idx[:, None] * e + e_idx[None, :]
            )

            s = tl.load(S + off_h).to(tl.float32)
            block_decay = tl.exp(-s * BLOCK).to(tl.float32)
            block_inv = 1.0 / block_decay
            current_init = tl.exp(-s * n).to(tl.float32)

            kv_acc = tl.load(KV_HISTORY_block_ptr, mask=mask).to(tl.float32)
            k = n // BLOCK

            for _ in range(0, k):
                kv_cur = tl.load(KV_block_ptr, mask=mask).to(tl.float32)
                new_acc = block_decay * kv_acc + kv_cur
                tl.store(KV_block_ptr, kv_acc.to(KV.dtype.element_ty), mask=mask)
                kv_acc = new_acc
                KV_block_ptr += d * e

            for _ in range(k, NUM_BLOCK):
                current_init *= block_inv
                kv_cur = tl.load(KV_block_ptr, mask=mask).to(tl.float32)
                new_acc = block_decay * kv_acc + kv_cur
                tl.store(KV_block_ptr, kv_acc.to(KV.dtype.element_ty), mask=mask)
                kv_acc = new_acc
                KV_block_ptr += d * e

            tl.store(KV_HISTORY_block_ptr, kv_acc, mask=mask)


def launch_fwd_kv_reduce(input_data):
    grid = (input_data["b"] * input_data["h"],)
    _fwd_kv_reduce[grid](**input_data)
    return
