import math

import torch
import torch_npu
import triton
import triton.language as tl

from torch import Tensor
from jaxtyping import Float
import triton.backends.ascend.runtime

device = torch.device("npu:0")
torch_npu.npu.set_device(device)

# 修补 triton-ascend autotuner 的 byte_per_numel 以支持 float8 类型
# 没有此 patch，autotune 在计算 fp8 tensor 内存占用时会因 KeyError 崩溃
try:
    from triton.backends.ascend.runtime.utils import byte_per_numel as _byte_per_numel

    if torch.float8_e4m3fn not in _byte_per_numel:
        _byte_per_numel[torch.float8_e4m3fn] = 1
    if torch.float8_e5m2 not in _byte_per_numel:
        _byte_per_numel[torch.float8_e5m2] = 1
except Exception as e:
    import warnings

    warnings.warn(
        f"Failed to patch byte_per_numel for float8 types: {e}. "
        "FlashAttention autotune may fail with float8 inputs.",
        RuntimeWarning,
    )


@triton.autotune(
    configs=[
        # 基于 autotune 结果精简：保留排名靠前的配置
        triton.Config({"BQ": 32, "BK": 128}),  # 最优（大多数场景）
        triton.Config({"BQ": 16, "BK": 256}),  # n=1024 最优
        triton.Config({"BQ": 32, "BK": 64}),  # 第二
        triton.Config({"BQ": 16, "BK": 128}),  # 第三
        triton.Config({"BQ": 64, "BK": 64}),  # 第四
        triton.Config({"BQ": 16, "BK": 64}),  # 第五
    ],
    key=["n", "D"],  # 当 n 或 D 变化时重新调优
)
@triton.jit
def flash_attention_forward_kernel(
    q,
    k,
    v,
    out,
    l_i,
    stride_qb,
    stride_qn,
    stride_qd,
    stride_kb,
    stride_kn,
    stride_kd,
    stride_vb,
    stride_vn,
    stride_vd,
    stride_ob,
    stride_on,
    stride_od,
    stride_lb,
    stride_ln,
    n: tl.int32,
    d_scale: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    D: tl.constexpr,
    eps: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_tq = tl.program_id(1)

    q_block_ptr = tl.make_block_ptr(
        base=q + pid_b * stride_qb,
        shape=(n, D),
        strides=(stride_qn, stride_qd),
        offsets=(pid_tq * BQ, 0),
        block_shape=(BQ, D),
        order=(1, 0),
    )
    k_block_ptr = tl.make_block_ptr(
        base=k + pid_b * stride_kb,
        shape=(D, n),
        strides=(stride_kd, stride_kn),
        offsets=(0, 0),
        block_shape=(D, BK),
        order=(0, 1),
    )
    v_block_ptr = tl.make_block_ptr(
        base=v + pid_b * stride_vb,
        shape=(n, D),
        strides=(stride_vn, stride_vd),
        offsets=(0, 0),
        block_shape=(BK, D),
        order=(1, 0),
    )
    o_block_ptr = tl.make_block_ptr(
        base=out + pid_b * stride_ob,
        shape=(n, D),
        strides=(stride_on, stride_od),
        offsets=(pid_tq * BQ, 0),
        block_shape=(BQ, D),
        order=(1, 0),
    )
    l_ptrs = l_i + pid_b * stride_lb + (pid_tq * BQ + tl.arange(0, BQ))

    m_i = tl.full([BQ], value=float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BQ], dtype=tl.float32)
    o_i = tl.zeros([BQ, D], dtype=tl.float32)

    q_i = tl.load(q_block_ptr, boundary_check=(0, 1))

    loop_end = tl.cdiv(n, BK)
    if IS_CAUSAL:
        loop_end = tl.cdiv((pid_tq + 1) * BQ, BK)

    # 预计算 causal mask 的 Q 索引（循环不变量）
    if IS_CAUSAL:
        offs_q = pid_tq * BQ + tl.arange(0, BQ)

    for j in range(loop_end):
        k_j = tl.load(k_block_ptr, boundary_check=(0, 1))
        v_j = tl.load(v_block_ptr, boundary_check=(0, 1))

        # tl.dot 保留输入原始类型(float8时为fp8×fp8 Cube高效计算)，
        # 乘以 d_scale 在 dot 之后，保持 float32 累积精度
        s_ij = tl.dot(q_i, k_j) * d_scale

        if IS_CAUSAL:
            offs_k = j * BK + tl.arange(0, BK)
            causal_mask = offs_q[:, None] >= offs_k[None, :]
            s_ij = tl.where(causal_mask, s_ij, -1e9)

        m_new = tl.maximum(m_i, tl.max(s_ij, axis=1))
        scale = tl.exp(m_i - m_new)
        p_ij = tl.exp(s_ij - m_new[:, None])

        l_new = scale * l_i + tl.sum(p_ij, axis=1)
        # PV dot: p_ij 转为 V 类型，使 Cube 使用输入原生类型高效计算
        # float32 时为 float32×float32，fp8 时为 fp8×fp8
        o_i = scale[:, None] * o_i + tl.dot(p_ij.to(v_j.dtype), v_j)

        l_i = l_new
        m_i = m_new

        k_block_ptr = tl.advance(k_block_ptr, (0, BK))
        v_block_ptr = tl.advance(v_block_ptr, (BK, 0))

    o_i /= l_i[:, None]
    l_i = m_i + tl.log(l_i + eps)

    tl.store(o_block_ptr, o_i.to(out.dtype.element_ty), boundary_check=(0, 1))
    tl.store(l_ptrs, l_i, mask=(pid_tq * BQ + tl.arange(0, BQ)) < n)


class FlashAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: Float[Tensor, "b n d"],
        k: Float[Tensor, "b n d"],
        v: Float[Tensor, "b n d"],
        is_causal=False,
        eps=1e-6,
    ):
        b, n, d = q.shape
        scale = 1.0 / math.sqrt(d)

        out = torch.empty_like(q)
        l_i = torch.empty((b, n), dtype=torch.float32, device=device)

        grid = lambda meta: (b, triton.cdiv(n, meta["BQ"]))

        flash_attention_forward_kernel[grid](
            q,
            k,
            v,
            out,
            l_i,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            l_i.stride(0),
            l_i.stride(1),
            n=n,
            d_scale=scale,
            IS_CAUSAL=is_causal,
            D=d,
            eps=eps,
        )
        ctx.save_for_backward(q, k, v, l_i, out)
        ctx.is_causal = is_causal
        return out

    @staticmethod
    def backward(ctx, *grad_out):
        q, k, v, out, l_i = ctx.saved_tensors
        is_causal = ctx.is_causal
        b, n, d = q.shape
        scale = 1.0 / math.sqrt(d)

        # float8 类型不支持 torch.matmul，需转换为 float32 计算
        if q.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            q = q.to(torch.float32)
            k = k.to(torch.float32)
            v = v.to(torch.float32)

        dQ, dK, dV = _flash_attn_backward(
            q, k, v, out, grad_out[0], l_i, scale, is_causal
        )
        dQ = dQ.to(device) if dQ.device != device else dQ
        dK = dK.to(device) if dK.device != device else dK
        dV = dV.to(device) if dV.device != device else dV
        return dQ, dK, dV, None, None


def _flash_attn_backward(q, k, v, out, do, l_i, scale, is_causal, max_chunk_size=4096):
    """
    反向传播，自动选择直接计算或分块计算
    """
    b, n, d = q.shape

    if n <= max_chunk_size:
        return _backward_direct(q, k, v, out, do, l_i, scale, is_causal)
    else:
        return _backward_chunked(
            q, k, v, out, do, l_i, scale, is_causal, chunk_size=max_chunk_size
        )


def _backward_direct(q, k, v, out, do, l_i, scale, is_causal):
    b, n, d = q.shape
    m = k.shape[1]

    s = torch.matmul(q, k.transpose(-2, -1)) * scale

    if is_causal:
        # Upper triangular (excluding diagonal)
        causal_mask = torch.ones_like(s, dtype=torch.bool).triu_(diagonal=1)
        s = s.masked_fill(causal_mask, float("-inf"))

    s_max = s.amax(dim=-1, keepdim=True).detach()  # stable max
    p_unmasked = (s - s_max).exp()
    p_sum = p_unmasked.sum(dim=-1, keepdim=True)

    p = p_unmasked / (p_sum + 1e-10)  # (b, q_len, k_len)

    if is_causal:
        p = p.masked_fill(causal_mask, 0.0)

    dv = torch.matmul(p.transpose(-2, -1), do)  # (b, n, d)

    dp = torch.matmul(do, v.transpose(-2, -1))  # (b, n, n)

    if is_causal:
        dp = dp.masked_fill(causal_mask, 0.0)

    p_dot_dp = torch.einsum("b q k, b q k -> b q", p, dp).unsqueeze(-1)  # (b, q, 1)
    ds = p * (dp - p_dot_dp)  # (b, q, k)

    dq = torch.matmul(ds, k) * scale
    dk = torch.matmul(ds.transpose(-2, -1), q) * scale
    return dq, dk, dv


def _backward_chunked(q, k, v, out, do, l_i, scale, is_causal, chunk_size=4096):
    """分块反向传播（大序列，避免 O(n²) 显存）"""
    b, n, d = q.shape
    dq = torch.zeros_like(q)
    dk = torch.zeros_like(k)
    dv = torch.zeros_like(v)

    causal_mask = None
    if is_causal:
        causal_mask = torch.triu(
            torch.ones(n, n, device=q.device, dtype=torch.bool), diagonal=1
        )

    for i in range(0, n, chunk_size):
        end_i = min(i + chunk_size, n)

        q_chunk = q[:, i:end_i]
        do_chunk = do[:, i:end_i]

        s_chunk = torch.matmul(q_chunk, k.transpose(-2, -1)) * scale

        if is_causal:
            mask_chunk = causal_mask[i:end_i, :]
            s_chunk = s_chunk.masked_fill(mask_chunk, float("-inf"))

        s_max = s_chunk.amax(dim=-1, keepdim=True).detach()
        p_chunk = (s_chunk - s_max).exp()
        p_sum = p_chunk.sum(dim=-1, keepdim=True)
        p_chunk = p_chunk / (p_sum + 1e-10)

        if is_causal:
            p_chunk = p_chunk.masked_fill(mask_chunk, 0.0)

        dv += torch.matmul(p_chunk.transpose(-2, -1), do_chunk)

        dp_chunk = torch.matmul(do_chunk, v.transpose(-2, -1))
        if is_causal:
            dp_chunk = dp_chunk.masked_fill(mask_chunk, 0.0)

        p_dot_dp = (p_chunk * dp_chunk).sum(dim=-1, keepdim=True)
        ds_chunk = p_chunk * (dp_chunk - p_dot_dp)

        dq[:, i:end_i] = torch.matmul(ds_chunk, k) * scale
        dk += torch.matmul(ds_chunk.transpose(-2, -1), q_chunk) * scale

    return dq, dk, dv
