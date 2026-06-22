import torch
import torch_npu
import triton
import triton.language as tl
from torch.utils.benchmark import Timer

# Maximum supported number of experts per token. Used as the upper bound for
# shape validation and for sizing the tiled Triton kernels. Centralized as a
# module-level constant so changes only need to be made in one place.
MAX_EXPERTS_LIMIT = 2048


@triton.jit
def _row_argmax_kernel(
    x_ptr,
    out_val_ptr,
    out_idx_ptr,
    stride_xm,
    stride_xe,
    stride_ov,
    stride_oi,
    num_cols,
    BLOCK_E: tl.constexpr,
    MAX_TILES: tl.constexpr,
):
    pid = tl.program_id(0)
    neg_inf = -float("inf")

    best_val = neg_inf
    best_idx = 0

    for t in range(MAX_TILES):
        start = t * BLOCK_E
        offs = start + tl.arange(0, BLOCK_E)
        mask = offs < num_cols

        ptrs = x_ptr + pid * stride_xm + offs * stride_xe
        vals = tl.load(ptrs, mask=mask, other=neg_inf).to(tl.float32)

        tile_max = tl.max(vals, axis=0)
        is_tile_max = vals == tile_max
        cand_idx = tl.where(is_tile_max, offs, num_cols)
        tile_idx = tl.min(cand_idx, axis=0)

        better = (tile_max > best_val) | (
            (tile_max == best_val) & (tile_idx < best_idx)
        )
        best_val = tl.where(better, tile_max, best_val)
        best_idx = tl.where(better, tile_idx, best_idx)

    tl.store(out_val_ptr + pid * stride_ov, best_val)
    tl.store(out_idx_ptr + pid * stride_oi, best_idx)


@triton.jit
def _mask_selected_kernel(
    x_ptr,
    sel_idx_ptr,
    stride_xm,
    stride_xe,
    stride_si,
):
    pid = tl.program_id(0)
    sel_idx = tl.load(sel_idx_ptr + pid * stride_si)
    ptr = x_ptr + pid * stride_xm + sel_idx * stride_xe
    tl.store(ptr, -float("inf"))


def _triton_topk_values_indices(
    x_2d_f32: torch.Tensor,
    k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if x_2d_f32.ndim != 2 or x_2d_f32.dtype != torch.float32 or not x_2d_f32.is_npu:
        raise ValueError("x_2d_f32 must be a 2D npu float32 tensor")

    m, n = x_2d_f32.shape
    if k < 1 or k > n:
        raise ValueError("k must satisfy 1 <= k <= x_2d_f32.shape[1]")

    work = x_2d_f32.contiguous().clone()
    out_vals = torch.empty((m, k), device=work.device, dtype=torch.float32)
    out_idx = torch.empty((m, k), device=work.device, dtype=torch.int32)

    block_e = 256
    max_tiles = (MAX_EXPERTS_LIMIT + block_e - 1) // block_e

    row_best_val = torch.empty((m,), device=work.device, dtype=torch.float32)
    row_best_idx = torch.empty((m,), device=work.device, dtype=torch.int32)

    for i in range(k):
        _row_argmax_kernel[(m,)](
            work,
            row_best_val,
            row_best_idx,
            work.stride(0),
            work.stride(1),
            row_best_val.stride(0),
            row_best_idx.stride(0),
            n,
            BLOCK_E=block_e,
            MAX_TILES=max_tiles,
            num_warps=4,
        )

        out_vals[:, i] = row_best_val
        out_idx[:, i] = row_best_idx

        _mask_selected_kernel[(m,)](
            work,
            row_best_idx,
            work.stride(0),
            work.stride(1),
            row_best_idx.stride(0),
            num_warps=1,
        )

    return out_vals, out_idx


@triton.jit
def _row_softmax_stats_kernel(
    x_ptr,
    stride_xm,
    stride_xe,
    row_max_ptr,
    row_denom_ptr,
    stride_rm,
    stride_rd,
    num_experts,
    BLOCK_E: tl.constexpr,
    MAX_TILES: tl.constexpr,
):
    pid = tl.program_id(0)
    neg_inf = -float("inf")
    row_max = neg_inf

    for t in range(MAX_TILES):
        start = t * BLOCK_E
        offs = start + tl.arange(0, BLOCK_E)
        mask = offs < num_experts
        x_ptrs = x_ptr + pid * stride_xm + offs * stride_xe
        x = tl.load(x_ptrs, mask=mask, other=neg_inf).to(tl.float32)
        tile_max = tl.max(x, axis=0)
        row_max = tl.maximum(row_max, tile_max)

    denom = 0.0
    for t in range(MAX_TILES):
        start = t * BLOCK_E
        offs = start + tl.arange(0, BLOCK_E)
        mask = offs < num_experts
        x_ptrs = x_ptr + pid * stride_xm + offs * stride_xe
        x = tl.load(x_ptrs, mask=mask, other=neg_inf).to(tl.float32)
        ex = tl.exp(x - row_max)
        ex = tl.where(mask, ex, 0.0)
        denom += tl.sum(ex, axis=0)

    tl.store(row_max_ptr + pid * stride_rm, row_max)
    tl.store(row_denom_ptr + pid * stride_rd, denom)


@triton.jit
def _norm_and_choice_tiled_kernel(
    x_ptr,
    bias_ptr,
    norm_ptr,
    choice_ptr,
    row_max_ptr,
    row_denom_ptr,
    stride_xm,
    stride_xe,
    stride_nm,
    stride_ne,
    stride_cm,
    stride_ce,
    stride_rm,
    stride_rd,
    num_experts,
    HAS_BIAS: tl.constexpr,
    NORM_TYPE: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_t = tl.program_id(1)

    offs = pid_t * BLOCK_E + tl.arange(0, BLOCK_E)
    mask = offs < num_experts

    x_ptrs = x_ptr + pid_m * stride_xm + offs * stride_xe
    x = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)

    if NORM_TYPE == 0:
        row_max = tl.load(row_max_ptr + pid_m * stride_rm)
        row_denom = tl.load(row_denom_ptr + pid_m * stride_rd)
        norm = tl.exp(x - row_max) / row_denom
    else:
        norm = 1.0 / (1.0 + tl.exp(-x))

    norm = tl.where(mask, norm, 0.0)
    finite = (norm == norm) & (norm < 1e20) & (norm > -1e20)
    norm = tl.where(mask & finite, norm, 0.0)

    tl.store(norm_ptr + pid_m * stride_nm + offs * stride_ne, norm, mask=mask)

    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        choice = norm + bias
    else:
        choice = norm

    tl.store(choice_ptr + pid_m * stride_cm + offs * stride_ce, choice, mask=mask)


def moe_gating_top_k_triton(
    x: torch.Tensor,
    bias_optional: torch.Tensor | None,
    k: int,
    k_group: int,
    group_count: int,
    routed_scaling_factor: float,
    eps: float,
    group_select_mode: int = 1,
    renorm: bool = True,
    norm_type: int = 0,
    out_flag: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """
    GPU Triton implementation of moe_gating_top_k.

    Args:
        x: [num_tokens, num_experts], fp16/bf16/fp32 npu tensor.
        bias_optional: [num_experts] or None. Used only for expert/group selection.
        k: final top-k experts.
        k_group: top-k selected groups.
        group_count: number of groups over expert dimension.
        routed_scaling_factor: output scaling factor.
        eps: epsilon for renormalization.
        group_select_mode: 0 => group score=max, 1 => group score=top2 sum.
        renorm: whether to renormalize selected routing weights.
        norm_type: 0 => softmax, 1 => sigmoid.
        out_flag: whether to return norm_out.

    Returns:
        y_out: [num_tokens, k], same dtype as x.
        expert_idx_out: [num_tokens, k], int32.
        norm_out: [num_tokens, num_experts], float32 when out_flag=True, else None.
    """
    if not x.is_npu:
        raise ValueError("x must be a npu tensor")
    if x.ndim != 2:
        raise ValueError("x must be 2D [num_tokens, num_experts]")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("x dtype must be float16/bfloat16/float32")

    num_tokens, num_experts = x.shape
    if num_experts > MAX_EXPERTS_LIMIT:
        raise ValueError(f"num_experts must be <= {MAX_EXPERTS_LIMIT}")
    if group_count <= 0 or num_experts % group_count != 0:
        raise ValueError("group_count must be >0 and divide num_experts")
    if not (1 <= k_group <= group_count):
        raise ValueError("k_group must satisfy 1 <= k_group <= group_count")

    experts_per_group = num_experts // group_count
    if k < 1 or k > k_group * experts_per_group:
        raise ValueError("k must satisfy 1 <= k <= k_group * experts_per_group")
    if group_select_mode not in (0, 1):
        raise ValueError("group_select_mode must be 0 or 1")
    if norm_type not in (0, 1):
        raise ValueError("norm_type must be 0 (softmax) or 1 (sigmoid)")
    if group_select_mode == 1 and experts_per_group < 2:
        raise ValueError("group_select_mode=1 requires at least 2 experts per group")

    if bias_optional is not None:
        if bias_optional.ndim != 1 or bias_optional.numel() != num_experts:
            raise ValueError("bias_optional must be 1D with length num_experts")
        if not bias_optional.is_npu:
            raise ValueError("bias_optional must be npu tensor")
        bias_f32 = bias_optional.contiguous().to(x.dtype).to(torch.float32)
    else:
        # Dummy tensor to satisfy Triton pointer argument.
        bias_f32 = torch.empty((1,), device=x.device, dtype=torch.float32)

    x_in = x.contiguous()
    norm_out = torch.empty(
        (num_tokens, num_experts), device=x.device, dtype=torch.float32
    )
    choice_scores = torch.empty(
        (num_tokens, num_experts), device=x.device, dtype=torch.float32
    )
    block_e = 256
    max_tiles = (MAX_EXPERTS_LIMIT + block_e - 1) // block_e
    num_tiles = (num_experts + block_e - 1) // block_e

    if norm_type == 0:
        row_max = torch.empty((num_tokens,), device=x.device, dtype=torch.float32)
        row_denom = torch.empty((num_tokens,), device=x.device, dtype=torch.float32)
        _row_softmax_stats_kernel[(num_tokens,)](
            x_in,
            x_in.stride(0),
            x_in.stride(1),
            row_max,
            row_denom,
            row_max.stride(0),
            row_denom.stride(0),
            num_experts,
            BLOCK_E=block_e,
            MAX_TILES=max_tiles,
            num_warps=4,
        )
    else:
        row_max = torch.empty((1,), device=x.device, dtype=torch.float32)
        row_denom = torch.empty((1,), device=x.device, dtype=torch.float32)

    _norm_and_choice_tiled_kernel[(num_tokens, num_tiles)](
        x_in,
        bias_f32,
        norm_out,
        choice_scores,
        row_max,
        row_denom,
        x_in.stride(0),
        x_in.stride(1),
        norm_out.stride(0),
        norm_out.stride(1),
        choice_scores.stride(0),
        choice_scores.stride(1),
        row_max.stride(0),
        row_denom.stride(0),
        num_experts,
        HAS_BIAS=bias_optional is not None,
        NORM_TYPE=norm_type,
        BLOCK_E=block_e,
        num_warps=4,
    )

    # Use Triton top-k kernels for group-score and expert selection.
    choice_grouped = choice_scores.view(num_tokens, group_count, experts_per_group)
    if group_select_mode == 0:
        group_scores = choice_grouped.max(dim=-1).values
    else:
        choice_grouped_flat = choice_grouped.reshape(
            num_tokens * group_count, experts_per_group
        )
        top2, _ = _triton_topk_values_indices(choice_grouped_flat, k=2)
        top2 = top2.view(num_tokens, group_count, 2)
        group_scores = top2.sum(dim=-1)

    _, selected_group_ids = _triton_topk_values_indices(
        group_scores.contiguous(), k=k_group
    )
    group_mask = torch.zeros(
        (num_tokens, group_count), dtype=torch.bool, device=x.device
    )
    group_mask.scatter_(1, selected_group_ids.to(torch.int64), True)
    score_mask = (
        group_mask.unsqueeze(-1)
        .expand(num_tokens, group_count, experts_per_group)
        .reshape(num_tokens, num_experts)
    )
    # In-place mask: write -inf into non-selected groups of choice_scores so the
    # top-k kernel reads from a single buffer and we don't allocate masked_choice.
    choice_scores.masked_fill_(~score_mask, float("-inf"))

    _, expert_idx_out = _triton_topk_values_indices(choice_scores, k=k)
    y = norm_out.gather(1, expert_idx_out.to(torch.int64))

    do_renorm = norm_type == 1
    if do_renorm:
        y = y / (y.sum(dim=-1, keepdim=True) + float(eps))
    y = y * float(routed_scaling_factor)

    y_out = y.to(dtype=x.dtype)
    return y_out, expert_idx_out, (norm_out if out_flag else None)


def moe_gating_top_k_reference(
    x: torch.Tensor,
    bias_optional: torch.Tensor | None,
    k: int,
    k_group: int,
    group_count: int,
    routed_scaling_factor: float,
    eps: float,
    group_select_mode: int = 1,
    renorm: bool = True,
    norm_type: int = 0,
    out_flag: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if norm_type == 0:
        norm_out = torch.softmax(x, dim=-1, dtype=torch.float32)
    else:
        norm_out = torch.sigmoid(x.to(torch.float32))

    if bias_optional is not None:
        choice = norm_out + bias_optional.to(device=x.device, dtype=x.dtype).to(
            torch.float32
        ).unsqueeze(0)
    else:
        choice = norm_out

    experts_per_group = x.shape[-1] // group_count
    choice_grouped = choice.view(x.shape[0], group_count, experts_per_group)
    if group_select_mode == 0:
        group_scores = choice_grouped.max(dim=-1).values
    else:
        top2 = torch.topk(choice_grouped, k=2, dim=-1).values
        group_scores = top2.sum(dim=-1)

    selected_group_ids = torch.topk(group_scores, k=k_group, dim=-1).indices
    group_mask = torch.zeros_like(group_scores, dtype=torch.bool)
    group_mask.scatter_(1, selected_group_ids, True)
    score_mask = (
        group_mask.unsqueeze(-1)
        .expand(x.shape[0], group_count, experts_per_group)
        .reshape(x.shape[0], x.shape[1])
    )
    masked_choice = choice.masked_fill(~score_mask, float("-inf"))

    expert_idx_out = torch.topk(masked_choice, k=k, dim=-1).indices.to(torch.int32)
    y = norm_out.gather(1, expert_idx_out.to(torch.int64))

    do_renorm = norm_type == 1
    if do_renorm:
        y = y / (y.sum(dim=-1, keepdim=True) + float(eps))
    y = y * float(routed_scaling_factor)

    y_out = y.to(x.dtype)
    return y_out, expert_idx_out, (norm_out if out_flag else None)


if __name__ == "__main__":
    torch.manual_seed(0)
    device = "npu"

    m, e = 16, 128
    k = 8
    k_group = 4
    group_count = 8
    routed_scaling_factor = 1.0
    eps = 1e-20
    group_select_mode = 1
    renorm = True
    norm_type = 0
    out_flag = True

    x = torch.randn(m, e, device=device, dtype=torch.bfloat16)
    bias = torch.randn(e, device=device, dtype=torch.float32)

    y1, idx1, n1 = moe_gating_top_k_triton(
        x,
        bias,
        k=k,
        k_group=k_group,
        group_count=group_count,
        routed_scaling_factor=routed_scaling_factor,
        eps=eps,
        group_select_mode=group_select_mode,
        renorm=renorm,
        norm_type=norm_type,
        out_flag=out_flag,
    )
    y2, idx2, n2 = moe_gating_top_k_reference(
        x,
        bias,
        k=k,
        k_group=k_group,
        group_count=group_count,
        routed_scaling_factor=routed_scaling_factor,
        eps=eps,
        group_select_mode=group_select_mode,
        renorm=renorm,
        norm_type=norm_type,
        out_flag=out_flag,
    )

    y3, idx3, n3 = torch_npu.npu_moe_gating_top_k(
        x,
        k,
        bias=bias.to(dtype=x.dtype).contiguous(),
        k_group=k_group,
        group_count=group_count,
        group_select_mode=group_select_mode,
        renorm=0,
        norm_type=norm_type,
        out_flag=out_flag,
        routed_scaling_factor=routed_scaling_factor,
        eps=eps,
    )

    print("triton vs reference idx equal:", torch.equal(idx1, idx2))
    print(
        "triton vs reference y max abs diff:",
        (y1.float() - y2.float()).abs().max().item(),
    )
    print("triton vs reference norm max abs diff:", (n1 - n2).abs().max().item())

    print("npu vs reference idx equal:", torch.equal(idx3, idx2))
    print(
        "npu vs reference y max abs diff:", (y3.float() - y2.float()).abs().max().item()
    )
    print("npu vs reference norm max abs diff:", (n3 - n2).abs().max().item())

    print("triton vs npu idx equal:", torch.equal(idx1, idx3))
    print("triton vs npu y max abs diff:", (y1.float() - y3.float()).abs().max().item())
    print("triton vs npu norm max abs diff:", (n1 - n3).abs().max().item())
