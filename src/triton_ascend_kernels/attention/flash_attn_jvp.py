# Copyright © 2026 Huawei Technologies Co., Ltd.
"""flash_attn_jvp：FlashAttention2 前向 + 闭式解 JVP。

数学形式（S 为缩放后打分，P 为 softmax 概率）：

    S   = (Q K^T) * scale
    P   = softmax(S)
    O   = P V
    dS  = (dQ K^T + Q dK^T) * scale
    W   = P ⊙ dS
    O1  = P dV
    O2  = W V
    r   = rowsum(W)
    dO  = O1 + O2 - r[:, None] * O
"""

import torch
import triton
import triton.language as tl

from triton_ascend_kernels.utils import is_arch35

# exp2 域 softmax 换算系数：1 / ln(2)
_SCALE_TO_EXP2 = 1.4426950408889634
# 掩码位置的极小值，保证 exp2 后为 0 且不产生 NaN
_MASK_FILL = -3.0e38


@triton.jit
def _jvp_fwd_aligned(
    q_buf,
    k_buf,
    v_buf,
    dq_buf,
    dk_buf,
    dv_buf,
    scale,
    out_buf,
    dout_buf,
    q_stride_b,
    q_stride_h,
    q_stride_row,
    q_stride_dim,
    k_stride_b,
    k_stride_h,
    k_stride_row,
    k_stride_dim,
    v_stride_b,
    v_stride_h,
    v_stride_row,
    v_stride_dim,
    o_stride_b,
    o_stride_h,
    o_stride_row,
    o_stride_dim,
    N_HEADS: tl.constexpr,
    Q_ROWS: tl.constexpr,
    KV_ROWS: tl.constexpr,
    QK_WIDTH: tl.constexpr,
    V_WIDTH: tl.constexpr,
    TILE_Q: tl.constexpr,
    TILE_KV: tl.constexpr,
    DOT_FP32: tl.constexpr,
    PROB_FP16: tl.constexpr,
    TANGENT_FP32: tl.constexpr,
):
    """形状整除快路径：不需要任何边界掩码。"""
    q_tile_id = tl.program_id(0)
    head_tile_id = tl.program_id(1)

    batch_id = head_tile_id // N_HEADS
    head_id = head_tile_id % N_HEADS

    row_ids = tl.max_contiguous(
        tl.multiple_of(q_tile_id * TILE_Q + tl.arange(0, TILE_Q), TILE_Q), TILE_Q
    )
    lane_ids = tl.max_contiguous(
        tl.multiple_of(tl.arange(0, TILE_KV), TILE_KV), TILE_KV
    )
    qk_lane = tl.max_contiguous(
        tl.multiple_of(tl.arange(0, QK_WIDTH), QK_WIDTH), QK_WIDTH
    )
    v_lane = tl.max_contiguous(tl.multiple_of(tl.arange(0, V_WIDTH), V_WIDTH), V_WIDTH)

    q_head_base = batch_id * q_stride_b + head_id * q_stride_h
    k_head_base = batch_id * k_stride_b + head_id * k_stride_h
    v_head_base = batch_id * v_stride_b + head_id * v_stride_h
    o_head_base = batch_id * o_stride_b + head_id * o_stride_h

    q_addr = (
        q_buf
        + q_head_base
        + row_ids[:, None] * q_stride_row
        + qk_lane[None, :] * q_stride_dim
    )
    dq_addr = (
        dq_buf
        + q_head_base
        + row_ids[:, None] * q_stride_row
        + qk_lane[None, :] * q_stride_dim
    )
    q_cur = tl.load(q_addr)
    dq_cur = tl.load(dq_addr)

    row_max = tl.full([TILE_Q], _MASK_FILL, dtype=tl.float32)
    row_sum = tl.zeros([TILE_Q], dtype=tl.float32)
    out_acc = tl.zeros([TILE_Q, V_WIDTH], dtype=tl.float32)
    grad_v_acc = tl.zeros([TILE_Q, V_WIDTH], dtype=tl.float32)
    mix_v_acc = tl.zeros([TILE_Q, V_WIDTH], dtype=tl.float32)
    row_weight_sum = tl.zeros([TILE_Q], dtype=tl.float32)

    scale_exp2 = scale * _SCALE_TO_EXP2

    for kv_start in range(0, KV_ROWS, TILE_KV):
        kv_rows = kv_start + lane_ids

        k_addr = (
            k_buf
            + k_head_base
            + kv_rows[None, :] * k_stride_row
            + qk_lane[:, None] * k_stride_dim
        )
        dk_addr = (
            dk_buf
            + k_head_base
            + kv_rows[None, :] * k_stride_row
            + qk_lane[:, None] * k_stride_dim
        )
        k_cur = tl.load(k_addr)
        dk_cur = tl.load(dk_addr)

        score = tl.dot(q_cur, k_cur).to(tl.float32) * scale_exp2

        next_max = tl.maximum(row_max, tl.max(score, axis=1))
        prob = tl.math.exp2(score - next_max[:, None])
        if PROB_FP16:
            prob = prob.to(q_cur.dtype)
        tile_prob_sum = tl.sum(prob.to(tl.float32), axis=1)
        rescale = tl.math.exp2(row_max - next_max)

        row_sum = row_sum * rescale + tile_prob_sum
        out_acc = out_acc * rescale[:, None]
        grad_v_acc = grad_v_acc * rescale[:, None]
        mix_v_acc = mix_v_acc * rescale[:, None]
        row_weight_sum = row_weight_sum * rescale

        v_addr = (
            v_buf
            + v_head_base
            + kv_rows[:, None] * v_stride_row
            + v_lane[None, :] * v_stride_dim
        )
        dv_addr = (
            dv_buf
            + v_head_base
            + kv_rows[:, None] * v_stride_row
            + v_lane[None, :] * v_stride_dim
        )
        v_cur = tl.load(v_addr)
        dv_cur = tl.load(dv_addr)

        dscore = (
            tl.dot(dq_cur, k_cur).to(tl.float32) + tl.dot(q_cur, dk_cur).to(tl.float32)
        ) * scale
        if PROB_FP16 and not TANGENT_FP32:
            dscore = dscore.to(q_cur.dtype)
        mix = prob * dscore
        row_weight_sum += tl.sum(mix.to(tl.float32), axis=1)

        if DOT_FP32:
            v_wide = v_cur.to(tl.float32)
            dv_wide = dv_cur.to(tl.float32)
            out_acc = tl.dot(prob.to(tl.float32), v_wide, out_acc)
            grad_v_acc = tl.dot(prob.to(tl.float32), dv_wide, grad_v_acc)
            mix_v_acc = tl.dot(mix.to(tl.float32), v_wide, mix_v_acc)
        else:
            if PROB_FP16:
                prob_dot = prob
                mix_dot = mix.to(v_cur.dtype) if TANGENT_FP32 else mix
            else:
                prob_dot = prob.to(v_cur.dtype)
                mix_dot = mix.to(v_cur.dtype)
            out_acc = tl.dot(prob_dot, v_cur, out_acc)
            grad_v_acc = tl.dot(prob_dot, dv_cur, grad_v_acc)
            mix_v_acc = tl.dot(mix_dot, v_cur, mix_v_acc)

        row_max = next_max

    row_sum_inv = 1.0 / row_sum
    out_val = out_acc * row_sum_inv[:, None]
    grad_v_val = grad_v_acc * row_sum_inv[:, None]
    mix_v_val = mix_v_acc * row_sum_inv[:, None]
    dscore_mean = row_weight_sum * row_sum_inv
    dout_val = grad_v_val + mix_v_val - dscore_mean[:, None] * out_val

    out_addr = (
        out_buf
        + o_head_base
        + row_ids[:, None] * o_stride_row
        + v_lane[None, :] * o_stride_dim
    )
    dout_addr = (
        dout_buf
        + o_head_base
        + row_ids[:, None] * o_stride_row
        + v_lane[None, :] * o_stride_dim
    )
    tl.store(out_addr, out_val.to(out_buf.dtype.element_ty))
    tl.store(dout_addr, dout_val.to(dout_buf.dtype.element_ty))


@triton.jit
def _jvp_fwd_padded(
    q_buf,
    k_buf,
    v_buf,
    dq_buf,
    dk_buf,
    dv_buf,
    scale,
    out_buf,
    dout_buf,
    q_stride_b,
    q_stride_h,
    q_stride_row,
    q_stride_dim,
    k_stride_b,
    k_stride_h,
    k_stride_row,
    k_stride_dim,
    v_stride_b,
    v_stride_h,
    v_stride_row,
    v_stride_dim,
    o_stride_b,
    o_stride_h,
    o_stride_row,
    o_stride_dim,
    N_HEADS: tl.constexpr,
    Q_ROWS: tl.constexpr,
    KV_ROWS: tl.constexpr,
    QK_WIDTH: tl.constexpr,
    V_WIDTH: tl.constexpr,
    TILE_Q: tl.constexpr,
    TILE_KV: tl.constexpr,
    DOT_FP32: tl.constexpr,
    PROB_FP16: tl.constexpr,
    TANGENT_FP32: tl.constexpr,
):
    """通用边界路径：query/kv 尾部块用掩码补齐。"""
    q_tile_id = tl.program_id(0)
    head_tile_id = tl.program_id(1)

    batch_id = head_tile_id // N_HEADS
    head_id = head_tile_id % N_HEADS

    row_ids = tl.max_contiguous(
        tl.multiple_of(q_tile_id * TILE_Q + tl.arange(0, TILE_Q), TILE_Q), TILE_Q
    )
    lane_ids = tl.max_contiguous(
        tl.multiple_of(tl.arange(0, TILE_KV), TILE_KV), TILE_KV
    )
    qk_lane = tl.max_contiguous(
        tl.multiple_of(tl.arange(0, QK_WIDTH), QK_WIDTH), QK_WIDTH
    )
    v_lane = tl.max_contiguous(tl.multiple_of(tl.arange(0, V_WIDTH), V_WIDTH), V_WIDTH)

    q_head_base = batch_id * q_stride_b + head_id * q_stride_h
    k_head_base = batch_id * k_stride_b + head_id * k_stride_h
    v_head_base = batch_id * v_stride_b + head_id * v_stride_h
    o_head_base = batch_id * o_stride_b + head_id * o_stride_h

    q_addr = (
        q_buf
        + q_head_base
        + row_ids[:, None] * q_stride_row
        + qk_lane[None, :] * q_stride_dim
    )
    dq_addr = (
        dq_buf
        + q_head_base
        + row_ids[:, None] * q_stride_row
        + qk_lane[None, :] * q_stride_dim
    )
    row_valid = row_ids < Q_ROWS
    q_cur = tl.load(q_addr, mask=row_valid[:, None], other=0.0)
    dq_cur = tl.load(dq_addr, mask=row_valid[:, None], other=0.0)

    row_max = tl.full([TILE_Q], _MASK_FILL, dtype=tl.float32)
    row_sum = tl.zeros([TILE_Q], dtype=tl.float32)
    out_acc = tl.zeros([TILE_Q, V_WIDTH], dtype=tl.float32)
    grad_v_acc = tl.zeros([TILE_Q, V_WIDTH], dtype=tl.float32)
    mix_v_acc = tl.zeros([TILE_Q, V_WIDTH], dtype=tl.float32)
    row_weight_sum = tl.zeros([TILE_Q], dtype=tl.float32)

    scale_exp2 = scale * _SCALE_TO_EXP2

    for kv_start in range(0, KV_ROWS, TILE_KV):
        kv_rows = kv_start + lane_ids
        kv_valid = kv_rows < KV_ROWS

        k_addr = (
            k_buf
            + k_head_base
            + kv_rows[None, :] * k_stride_row
            + qk_lane[:, None] * k_stride_dim
        )
        dk_addr = (
            dk_buf
            + k_head_base
            + kv_rows[None, :] * k_stride_row
            + qk_lane[:, None] * k_stride_dim
        )
        k_cur = tl.load(k_addr, mask=kv_valid[None, :], other=0.0)
        dk_cur = tl.load(dk_addr, mask=kv_valid[None, :], other=0.0)

        score = tl.dot(q_cur, k_cur).to(tl.float32) * scale_exp2
        score = tl.where(kv_valid[None, :], score, _MASK_FILL)

        next_max = tl.maximum(row_max, tl.max(score, axis=1))
        prob = tl.math.exp2(score - next_max[:, None])
        if PROB_FP16:
            prob = prob.to(q_cur.dtype)
        tile_prob_sum = tl.sum(prob.to(tl.float32), axis=1)
        rescale = tl.math.exp2(row_max - next_max)

        row_sum = row_sum * rescale + tile_prob_sum
        out_acc = out_acc * rescale[:, None]
        grad_v_acc = grad_v_acc * rescale[:, None]
        mix_v_acc = mix_v_acc * rescale[:, None]
        row_weight_sum = row_weight_sum * rescale

        v_addr = (
            v_buf
            + v_head_base
            + kv_rows[:, None] * v_stride_row
            + v_lane[None, :] * v_stride_dim
        )
        dv_addr = (
            dv_buf
            + v_head_base
            + kv_rows[:, None] * v_stride_row
            + v_lane[None, :] * v_stride_dim
        )
        v_cur = tl.load(v_addr, mask=kv_valid[:, None], other=0.0)
        dv_cur = tl.load(dv_addr, mask=kv_valid[:, None], other=0.0)

        dscore = (
            tl.dot(dq_cur, k_cur).to(tl.float32) + tl.dot(q_cur, dk_cur).to(tl.float32)
        ) * scale
        if PROB_FP16 and not TANGENT_FP32:
            dscore = dscore.to(q_cur.dtype)
        dscore = tl.where(kv_valid[None, :], dscore, 0.0)

        mix = prob * dscore
        row_weight_sum += tl.sum(mix.to(tl.float32), axis=1)

        if DOT_FP32:
            v_wide = v_cur.to(tl.float32)
            dv_wide = dv_cur.to(tl.float32)
            out_acc = tl.dot(prob.to(tl.float32), v_wide, out_acc)
            grad_v_acc = tl.dot(prob.to(tl.float32), dv_wide, grad_v_acc)
            mix_v_acc = tl.dot(mix.to(tl.float32), v_wide, mix_v_acc)
        else:
            if PROB_FP16:
                prob_dot = prob
                mix_dot = mix.to(v_cur.dtype) if TANGENT_FP32 else mix
            else:
                prob_dot = prob.to(v_cur.dtype)
                mix_dot = mix.to(v_cur.dtype)
            out_acc = tl.dot(prob_dot, v_cur, out_acc)
            grad_v_acc = tl.dot(prob_dot, dv_cur, grad_v_acc)
            mix_v_acc = tl.dot(mix_dot, v_cur, mix_v_acc)

        row_max = next_max

    row_sum_inv = 1.0 / row_sum
    out_val = out_acc * row_sum_inv[:, None]
    grad_v_val = grad_v_acc * row_sum_inv[:, None]
    mix_v_val = mix_v_acc * row_sum_inv[:, None]
    dscore_mean = row_weight_sum * row_sum_inv
    dout_val = grad_v_val + mix_v_val - dscore_mean[:, None] * out_val

    out_addr = (
        out_buf
        + o_head_base
        + row_ids[:, None] * o_stride_row
        + v_lane[None, :] * o_stride_dim
    )
    dout_addr = (
        dout_buf
        + o_head_base
        + row_ids[:, None] * o_stride_row
        + v_lane[None, :] * o_stride_dim
    )
    tl.store(out_addr, out_val.to(out_buf.dtype.element_ty), mask=row_valid[:, None])
    tl.store(dout_addr, dout_val.to(dout_buf.dtype.element_ty), mask=row_valid[:, None])


def _check_inputs(q, k, v, dq, dk, dv):
    shapes = [tensor.ndim for tensor in (q, k, v, dq, dk, dv)]
    if any(rank != 4 for rank in shapes):
        raise ValueError("q/k/v/dq/dk/dv 必须为 4 维张量")
    if not (q.shape[0] == k.shape[0] == v.shape[0]):
        raise ValueError("q/k/v 的 batch 维不一致")
    if not (q.shape[1] == k.shape[1] == v.shape[1]):
        raise ValueError("q/k/v 的 head 维不一致")
    if q.shape[-1] != k.shape[-1]:
        raise ValueError("q/k 的 head_dim 不一致")
    if v.shape[2] != k.shape[2]:
        raise ValueError("v/k 的序列长度不一致")
    if dq.shape != q.shape or dk.shape != k.shape or dv.shape != v.shape:
        raise ValueError("切换张量形状必须与主张量一致")
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("仅支持 float16/bfloat16")
    if not (q.dtype == k.dtype == v.dtype == dq.dtype == dk.dtype == dv.dtype):
        raise ValueError("全部输入张量的 dtype 必须一致")


def flash_attn_jvp_fwd(
    q,
    k,
    v,
    dq,
    dk,
    dv,
    sm_scale=None,
    block_m=None,
    block_n=None,
    fp32_dot=None,
    fp16_score=None,
    tsp32=None,
    num_warps=None,
    exact_tile=None,
):
    """FlashAttention2 前向 + JVP，返回 (out, dout)。"""
    _check_inputs(q, k, v, dq, dk, dv)

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    dq = dq.contiguous()
    dk = dk.contiguous()
    dv = dv.contiguous()

    batch, heads, q_len, qk_width = q.shape
    kv_len, v_width = v.shape[2], v.shape[3]
    if sm_scale is None:
        sm_scale = qk_width ** (-0.5)

    on_new_arch = is_arch35()
    tile_q_given = block_m is not None
    tile_kv_given = block_n is not None
    if fp32_dot is None:
        fp32_dot = False
        if on_new_arch and v_width not in (64, 128):
            fp32_dot = True
    if block_m is None or block_n is None:
        block_m, block_n = 32, 128
    tsp32 = False
    if on_new_arch and v_width == 64 and not tile_q_given and kv_len < block_n:
        if fp16_score is None:
            fp16_score = True
            tsp32 = True
        if not tile_kv_given:
            block_n = 128
    if fp16_score is None:
        fp16_score = not on_new_arch
    if exact_tile is None:
        exact_tile = (q_len % block_m == 0) and (kv_len % block_n == 0)

    out = torch.empty((batch, heads, q_len, v_width), device=q.device, dtype=q.dtype)
    dout = torch.empty_like(out)

    launch_grid = (triton.cdiv(q_len, block_m), batch * heads)
    launch_kw = {}
    if num_warps is not None:
        launch_kw["num_warps"] = num_warps
    entry = _jvp_fwd_aligned if exact_tile else _jvp_fwd_padded
    entry[launch_grid](
        q,
        k,
        v,
        dq,
        dk,
        dv,
        float(sm_scale),
        out,
        dout,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        heads,
        q_len,
        kv_len,
        qk_width,
        v_width,
        block_m,
        block_n,
        fp32_dot,
        fp16_score,
        tsp32,
        **launch_kw,
    )
    return out, dout


class ModelNew(torch.nn.Module):
    def __init__(self, sm_scale=None, block_m=None, block_n=None):
        super().__init__()
        self.sm_scale = sm_scale
        self.block_m = block_m
        self.block_n = block_n

    def forward(self, q, k, v, dq, dk, dv):
        return flash_attn_jvp_fwd(
            q,
            k,
            v,
            dq,
            dk,
            dv,
            sm_scale=self.sm_scale,
            block_m=self.block_m,
            block_n=self.block_n,
        )
