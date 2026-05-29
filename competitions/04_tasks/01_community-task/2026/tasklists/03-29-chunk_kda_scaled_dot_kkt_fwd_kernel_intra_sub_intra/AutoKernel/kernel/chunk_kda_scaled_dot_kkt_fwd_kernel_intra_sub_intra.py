@triton.jit(do_not_specialize=["T"])
def chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra(
    q,
    k,
    g,
    beta,
    A,
    Aqk,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t, i_i_raw, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)

    NI: tl.constexpr = BT // BC
    MERGE: tl.constexpr = 2
    HALF_NI: tl.constexpr = NI // MERGE

    if i_i_raw >= HALF_NI:
        return

    i_b = i_bh // H
    i_h = i_bh % H

    if IS_VARLEN:
        i_n, i_t = (
            tl.load(chunk_indices + i_t * 2).to(tl.int32),
            tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32),
        )
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        T = eos - bos
    else:
        bos = i_b * T

    HK: tl.constexpr = H * K
    HBT: tl.constexpr = H * BT
    BC_HK: tl.constexpr = BC * H * K

    off_bc = tl.arange(0, BC)
    off_bk = tl.arange(0, BK)
    off_bc_f = off_bc.to(tl.float32)
    mask_gt = tl.where(off_bc_f[:, None] > off_bc_f[None, :], 1.0, 0.0)
    mask_ge_s = tl.where(off_bc_f[:, None] >= off_bc_f[None, :], scale, 0.0)

    mask_bk = off_bk < K

    in_base = (bos * H + i_h) * K
    out_base = bos * HBT + i_h * BT
    row_start_0 = i_t * BT + i_i_raw * MERGE * BC
    off_rows_0 = row_start_0 + off_bc

    ptrs_in_base = in_base + off_rows_0[:, None] * HK + off_bk[None, :]

    for sub in tl.range(MERGE, num_stages=2):
        mask_row = (off_rows_0 + sub * BC) < T
        mask_in = mask_row[:, None] & mask_bk[None, :]

        ptrs_in = ptrs_in_base + sub * BC_HK
        b_q = tl.load(q + ptrs_in, mask=mask_in, other=0.0)
        b_k = tl.load(k + ptrs_in, mask=mask_in, other=0.0)
        b_g = tl.load(g + ptrs_in, mask=mask_in, other=0.0)

        beta_contig_base = (bos + row_start_0 + sub * BC) * H
        mask_beta = (row_start_0 + sub * BC + tl.arange(0, BC * H) // H) < T
        b_beta_block = tl.load(
            beta + beta_contig_base + tl.arange(0, BC * H), mask=mask_beta, other=0.0
        )
        b_beta = tl.gather(b_beta_block, off_bc * H + i_h, axis=0)

        b_exp_g = tl.exp(b_g)
        b_kl = b_k * b_beta[:, None] * b_exp_g
        b_kr = b_k / b_exp_g
        b_ql = b_q * b_exp_g

        b_kr_3d = b_kr[None, :, :]
        b_A = tl.sum(b_kl[:, None, :] * b_kr_3d, axis=2)
        b_Aqk = tl.sum(b_ql[:, None, :] * b_kr_3d, axis=2)

        b_A = b_A * mask_gt
        b_Aqk = b_Aqk * mask_ge_s

        i_i = i_i_raw * MERGE + sub
        ptrs_out = (
            out_base
            + (off_rows_0 + sub * BC)[:, None] * HBT
            + (i_i * BC + off_bc[None, :])
        )
        mask_out = mask_row[:, None] & (off_bc[None, :] >= 0)
        tl.store(A + ptrs_out, b_A, mask=mask_out)
        tl.store(Aqk + ptrs_out, b_Aqk, mask=mask_out)
