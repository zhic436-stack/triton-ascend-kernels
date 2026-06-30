import torch

import triton
import triton.language as tl
import triton.language.extra.cann.extension as extension


@triton.heuristics(
    {
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "IS_CONTINUOUS_BATCHING": lambda args: args["ssm_state_indices"] is not None,
        "IS_SPEC_DECODING": lambda args: args["num_accepted_tokens"] is not None,
        "BT": lambda args: min(triton.next_power_of_2(args["T"]), 16),
        "IS_MASK_K": lambda args: args["K"] % args["BK"] != 0,
        "IS_MASK_V": lambda args: args["V"] % args["BV"] != 0,
        "IS_MASK_T": lambda args: args["T"] % args["BT"] != 0,
        "IS_BIG_T": lambda args: args["T"] > args["BT"],
    }
)
@triton.jit(do_not_specialize=["N", "T"])
def fused_recurrent_gated_delta_rule_fwd_kernel(
    q,
    k,
    v,
    g,
    beta,
    o,
    h0,
    ht,
    cu_seqlens,
    ssm_state_indices,
    num_accepted_tokens,
    scale,
    N: tl.int64,  # num of sequences
    T: tl.int64,  # num of tokens
    B: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    stride_init_state_token: tl.constexpr,
    stride_final_state_token: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    stride_indices_tok: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,  # whether to use initial state
    INPLACE_FINAL_STATE: tl.constexpr,  # whether to store final state inplace
    IS_BETA_HEADWISE: tl.constexpr,  # whether beta is headwise vector or scalar,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    IS_CONTINUOUS_BATCHING: tl.constexpr,
    IS_SPEC_DECODING: tl.constexpr,
    IS_KDA: tl.constexpr,
    BT: tl.constexpr,
    IS_MASK_K: tl.constexpr,
    IS_MASK_V: tl.constexpr,
    IS_MASK_T: tl.constexpr,
    IS_BIG_T: tl.constexpr,
):
    i_v, i_nh = tl.program_id(1), tl.program_id(2)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)
    if IS_VARLEN:
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int64),
            tl.load(cu_seqlens + i_n + 1).to(tl.int64),
        )
        T = eos - bos
        if T == 0:
            # no tokens to process for this sequence
            return
    else:
        bos, eos = i_n * T, i_n * T + T

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    o_t = tl.arange(0, BT)
    o_bt = bos + o_t

    p_q = q + (o_bt[:, None] * H + i_h) * K + o_k[None, :]
    p_k = k + (o_bt[:, None] * H + i_h) * K + o_k[None, :]
    p_v = v + (o_bt[:, None] * HV + i_hv) * V + o_v[None, :]
    if IS_BETA_HEADWISE:
        p_beta = beta + (o_bt[:, None] * HV + i_hv) * V + o_v[None, :]
    else:
        p_beta = beta + o_bt * HV + i_hv
    if IS_KDA:
        p_g = g + (o_bt[:, None] * HV + i_hv) * K + o_k[None, :]
    else:
        p_g = g + o_bt * HV + i_hv
    p_o = o + (bos * HV + i_hv) * V + o_v

    if IS_MASK_V:
        mask_v = o_v < V
    if IS_MASK_T:
        mask_t = o_t < T
    if IS_MASK_K or IS_MASK_V:
        mask_kv = (o_k < K)[:, None] & (o_v < V)[None, :]
    if IS_MASK_T or IS_MASK_K:
        mask_tk = (o_t < T)[:, None] & (o_k < K)[None, :]
    if IS_MASK_T or IS_MASK_V:
        mask_tv = (o_t < T)[:, None] & (o_v < V)[None, :]

    b_h = tl.zeros([BK, BV], dtype=tl.float32)
    if USE_INITIAL_STATE:
        if IS_CONTINUOUS_BATCHING:
            if IS_SPEC_DECODING:
                i_t = tl.load(num_accepted_tokens + i_n).to(tl.int64) - 1
            else:
                i_t = 0
            p_h0 = (
                h0
                + tl.load(ssm_state_indices + i_n * stride_indices_seq + i_t).to(
                    tl.int64
                )
                * stride_init_state_token
            )
        else:
            p_h0 = h0 + i_n * HV * K * V
        p_h0 = p_h0 + i_hv * K * V + o_k[:, None] * V + o_v[None, :]
        if IS_MASK_K or IS_MASK_V:
            b_h += tl.load(p_h0, mask=mask_kv, other=0).to(tl.float32)
        else:
            b_h += tl.load(p_h0).to(tl.float32)

    if IS_BIG_T:
        for i_bt in range(0, T, BT):
            if IS_MASK_T or IS_MASK_K:
                B_q = tl.load(p_q, mask=mask_tk, other=0).to(tl.float32)
                B_k = tl.load(p_k, mask=mask_tk, other=0).to(tl.float32)
            else:
                B_q = tl.load(p_q).to(tl.float32)
                B_k = tl.load(p_k).to(tl.float32)
            if IS_MASK_T or IS_MASK_V:
                B_v = tl.load(p_v, mask=mask_tv, other=0).to(tl.float32)
            else:
                B_v = tl.load(p_v).to(tl.float32)
            if IS_BETA_HEADWISE:
                if IS_MASK_T or IS_MASK_V:
                    B_beta = tl.load(p_beta, mask=mask_tv, other=0).to(tl.float32)
                else:
                    B_beta = tl.load(p_beta).to(tl.float32)
            else:
                if IS_MASK_T or IS_MASK_V:
                    B_beta = tl.load(p_beta, mask=mask_t, other=0).to(tl.float32)
                else:
                    B_beta = tl.load(p_beta).to(tl.float32)
            if IS_KDA:
                if IS_MASK_T:
                    B_g = tl.load(p_g, mask=mask_tk, other=0).to(tl.float32)
                else:
                    B_g = tl.load(p_g).to(tl.float32)
            else:
                if IS_MASK_T:
                    B_g = tl.load(p_g, mask=mask_t, other=0).to(tl.float32)
                else:
                    B_g = tl.load(p_g).to(tl.float32)
                B_g = tl.exp(B_g)

            for i_t in range(0, min(T - i_bt, BT)):
                b_q = tl.reshape(
                    extension.extract_slice(B_q, (i_t, 0), (1, BK), (1, 1)), [BK]
                )
                b_k = tl.reshape(
                    extension.extract_slice(B_k, (i_t, 0), (1, BK), (1, 1)), [BK]
                )
                b_v = tl.reshape(
                    extension.extract_slice(B_v, (i_t, 0), (1, BV), (1, 1)), [BV]
                )

                if USE_QK_L2NORM_IN_KERNEL:
                    q_norm = tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
                    k_norm = tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
                    b_q = b_q * scale / q_norm
                    b_k = b_k / k_norm
                else:
                    b_q = b_q * scale
                # [BK, BV]
                if not IS_KDA:
                    b_g = extension.get_element(B_g, (i_t,))
                else:
                    b_g = tl.reshape(
                        extension.extract_slice(B_g, (i_t, 0), (1, BK), (1, 1)), [BK, 1]
                    )
                    b_g = tl.exp(b_g)
                b_h *= b_g
                # [BV]
                b_v -= tl.sum(tl.trans(b_h * b_k[:, None], [1, 0]), 1)
                if IS_BETA_HEADWISE:
                    b_beta = tl.reshape(
                        extension.extract_slice(B_beta, (i_t, 0), (1, BV), (1, 1)), [BV]
                    )
                else:
                    b_beta = extension.get_element(B_beta, (i_t,))
                b_v *= b_beta
                # [BK, BV]
                b_h += b_k[:, None] * b_v[None, :]
                # [BV]
                b_o = tl.sum(tl.trans(b_h * b_q[:, None], [1, 0]), 1)
                if IS_MASK_V:
                    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)
                else:
                    tl.store(p_o, b_o.to(p_o.dtype.element_ty))

                # keep the states for multi-query tokens
                if INPLACE_FINAL_STATE:
                    p_ht = (
                        ht
                        + tl.load(
                            ssm_state_indices + i_n * stride_indices_seq + i_bt + i_t
                        ).to(tl.int64)
                        * stride_final_state_token
                    )
                else:
                    p_ht = ht + (bos + i_bt + i_t) * stride_final_state_token
                p_ht = p_ht + i_hv * K * V + o_k[:, None] * V + o_v[None, :]
                if IS_MASK_K or IS_MASK_V:
                    tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_kv)
                else:
                    tl.store(p_ht, b_h.to(p_ht.dtype.element_ty))

                p_o += HV * V

            p_q += BT * H * K
            p_k += BT * H * K
            p_v += BT * HV * V
            p_g += BT * HV * (K if IS_KDA else 1)
            p_beta += BT * HV * (V if IS_BETA_HEADWISE else 1)
    else:
        if IS_MASK_T or IS_MASK_K:
            B_q = tl.load(p_q, mask=mask_tk, other=0).to(tl.float32)
            B_k = tl.load(p_k, mask=mask_tk, other=0).to(tl.float32)
        else:
            B_q = tl.load(p_q).to(tl.float32)
            B_k = tl.load(p_k).to(tl.float32)
        if IS_MASK_T or IS_MASK_V:
            B_v = tl.load(p_v, mask=mask_tv, other=0).to(tl.float32)
        else:
            B_v = tl.load(p_v).to(tl.float32)
        if IS_BETA_HEADWISE:
            if IS_MASK_T or IS_MASK_V:
                B_beta = tl.load(p_beta, mask=mask_tv, other=0).to(tl.float32)
            else:
                B_beta = tl.load(p_beta).to(tl.float32)
        else:
            if IS_MASK_T or IS_MASK_V:
                B_beta = tl.load(p_beta, mask=mask_t, other=0).to(tl.float32)
            else:
                B_beta = tl.load(p_beta).to(tl.float32)
        if IS_KDA:
            if IS_MASK_T:
                B_g = tl.load(p_g, mask=mask_tk, other=0).to(tl.float32)
            else:
                B_g = tl.load(p_g).to(tl.float32)
        else:
            if IS_MASK_T:
                B_g = tl.load(p_g, mask=mask_t, other=0).to(tl.float32)
            else:
                B_g = tl.load(p_g).to(tl.float32)
            B_g = tl.exp(B_g)
        for i_t in range(T if IS_MASK_T else BT):
            b_q = tl.reshape(
                extension.extract_slice(B_q, (i_t, 0), (1, BK), (1, 1)), [BK]
            )
            b_k = tl.reshape(
                extension.extract_slice(B_k, (i_t, 0), (1, BK), (1, 1)), [BK]
            )
            b_v = tl.reshape(
                extension.extract_slice(B_v, (i_t, 0), (1, BV), (1, 1)), [BV]
            )
            if USE_QK_L2NORM_IN_KERNEL:
                q_norm = tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
                k_norm = tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
                b_q = b_q * scale / q_norm
                b_k = b_k / k_norm
            else:
                b_q = b_q * scale
            if not IS_KDA:
                b_g = extension.get_element(B_g, (i_t,))
            else:
                b_g = tl.reshape(
                    extension.extract_slice(B_g, (i_t, 0), (1, BK), (1, 1)), [BK, 1]
                )
                b_g = tl.exp(b_g)
            b_h *= b_g
            b_v -= tl.sum(tl.trans(b_h * b_k[:, None], [1, 0]), 1)
            if IS_BETA_HEADWISE:
                b_beta = tl.reshape(
                    extension.extract_slice(B_beta, (i_t, 0), (1, BV), (1, 1)), [BV]
                )
            else:
                b_beta = extension.get_element(B_beta, (i_t,))
            b_v *= b_beta
            b_h += b_k[:, None] * b_v[None, :]
            b_o = tl.sum(tl.trans(b_h * b_q[:, None], [1, 0]), 1)
            if IS_MASK_V:
                tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)
            else:
                tl.store(p_o, b_o.to(p_o.dtype.element_ty))
            if INPLACE_FINAL_STATE:
                p_ht = (
                    ht
                    + tl.load(ssm_state_indices + i_n * stride_indices_seq + i_t).to(
                        tl.int64
                    )
                    * stride_final_state_token
                )
            else:
                p_ht = ht + (bos + i_t) * stride_final_state_token
            p_ht = p_ht + i_hv * K * V + o_k[:, None] * V + o_v[None, :]
            if IS_MASK_K or IS_MASK_V:
                tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_kv)
            else:
                tl.store(p_ht, b_h.to(p_ht.dtype.element_ty))
            p_o += HV * V


def fused_recurrent_gated_delta_rule_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    inplace_final_state: bool = True,
    cu_seqlens: torch.LongTensor | None = None,
    ssm_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, H, K, V = *k.shape, v.shape[-1]
    HV = v.shape[2]
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    BK, BV = triton.next_power_of_2(K), min(triton.next_power_of_2(V), 32)
    NK, NV = triton.cdiv(K, BK), triton.cdiv(V, BV)
    assert NK == 1, "NK > 1 is not supported yet"

    o = q.new_empty(NK, *v.shape)
    if inplace_final_state:
        final_state = initial_state
    elif cu_seqlens is None:
        final_state = q.new_empty(B * T, HV, K, V, dtype=initial_state.dtype)
    else:
        final_state = q.new_empty(T, HV, K, V, dtype=initial_state.dtype)

    stride_init_state_token = initial_state.stride(0)
    stride_final_state_token = final_state.stride(0)

    if ssm_state_indices is None:
        stride_indices_seq, stride_indices_tok = 1, 1
    elif ssm_state_indices.ndim == 1:
        stride_indices_seq, stride_indices_tok = ssm_state_indices.stride(0), 1
    else:
        stride_indices_seq, stride_indices_tok = ssm_state_indices.stride()

    grid = (NK, NV, N * HV)
    fused_recurrent_gated_delta_rule_fwd_kernel[grid](
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        o=o,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices,
        num_accepted_tokens=num_accepted_tokens,
        scale=scale,
        N=N,
        T=T,
        B=B,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        stride_init_state_token=stride_init_state_token,
        stride_final_state_token=stride_final_state_token,
        stride_indices_seq=stride_indices_seq,
        stride_indices_tok=stride_indices_tok,
        IS_BETA_HEADWISE=beta.ndim == v.ndim,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        INPLACE_FINAL_STATE=inplace_final_state,
        IS_KDA=g.ndim == k.ndim,
    )
    o = o.squeeze(0)
    return o, final_state


class FusedRecurrentFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float,
        initial_state: torch.Tensor,
        inplace_final_state: bool = True,
        cu_seqlens: torch.LongTensor | None = None,
        ssm_state_indices: torch.Tensor | None = None,
        num_accepted_tokens: torch.Tensor | None = None,
        use_qk_l2norm_in_kernel: bool = False,
    ):
        o, final_state = fused_recurrent_gated_delta_rule_fwd(
            q=q.contiguous(),
            k=k.contiguous(),
            v=v.contiguous(),
            g=g.contiguous(),
            beta=beta.contiguous(),
            scale=scale,
            initial_state=initial_state,
            inplace_final_state=inplace_final_state,
            cu_seqlens=cu_seqlens,
            ssm_state_indices=ssm_state_indices,
            num_accepted_tokens=num_accepted_tokens,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )

        return o, final_state


def fused_recurrent_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor = None,
    scale: float = None,
    initial_state: torch.Tensor = None,
    inplace_final_state: bool = True,
    cu_seqlens: torch.LongTensor | None = None,
    ssm_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    if cu_seqlens is not None and q.shape[0] != 1:
        raise ValueError(
            f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`."
            f"Please flatten variable-length inputs before processing."
        )
    if scale is None:
        scale = k.shape[-1] ** -0.5
    else:
        assert scale > 0, "scale must be positive"
    if beta is None:
        beta = torch.ones_like(q[..., 0])
    o, final_state = FusedRecurrentFunction.apply(
        q,
        k,
        v,
        g,
        beta,
        scale,
        initial_state,
        inplace_final_state,
        cu_seqlens,
        ssm_state_indices,
        num_accepted_tokens,
        use_qk_l2norm_in_kernel,
    )
    return o, final_state
