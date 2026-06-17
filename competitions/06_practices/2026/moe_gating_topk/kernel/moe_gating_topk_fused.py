import torch
import torch_npu
import triton
import triton.language as tl
import triton.backends.ascend.runtime  # 启用 Ascend autotune 扩展


#
# 设计：
#   1. grid 1D 强行固定为核数 -> 保证 program 核数
#   2. BLOCK_M 根据 num_tokens 动态计算：BLOCK_M = cdiv(num_tokens, 56)
#   3. 因为 BLOCK_M 随着输入动态变化，它从 tl.constexpr 降级为普通入参变量
#   4. 内部使用 tl.range(0, BLOCK_M) 顺序处理该 program 负责的 token


@triton.jit
def _moe_gating_topk_fused_single_kernel(
    x_ptr,
    bias_ptr,
    y_ptr,
    expert_idx_ptr,
    norm_out_ptr,
    stride_xm,
    stride_xe,
    stride_ym,
    stride_yk,
    stride_im,
    stride_ik,
    stride_nm,
    stride_ne,
    num_tokens,
    num_experts,
    group_count,
    experts_per_group,
    routed_scaling_factor,
    eps,
    BLOCK_M,  # <--- 注意：这里移除了 tl.constexpr，变成普通入参
    HAS_BIAS: tl.constexpr,
    NORM_TYPE: tl.constexpr,
    GROUP_SELECT_MODE: tl.constexpr,
    RENORM: tl.constexpr,
    OUT_FLAG: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_EPG: tl.constexpr,
    K: tl.constexpr,
    K_GROUP: tl.constexpr,
    MAX_K: tl.constexpr,
):
    pid = tl.program_id(0)

    # Expert 维度
    offs_g = tl.arange(0, BLOCK_G)
    offs_epg = tl.arange(0, BLOCK_EPG)
    offs_2d = offs_g[:, None] * experts_per_group + offs_epg[None, :]
    expert_mask_2d = (
        (offs_g[:, None] < group_count)
        & (offs_epg[None, :] < experts_per_group)
        & (offs_2d < num_experts)
    )
    k_axis = tl.arange(0, MAX_K)

    # Bias 与 token 无关，循环外加载一次
    if HAS_BIAS:
        bias_2d_const = tl.load(bias_ptr + offs_2d, mask=expert_mask_2d, other=0.0).to(
            tl.float32
        )
    else:
        bias_2d_const = tl.zeros((BLOCK_G, BLOCK_EPG), dtype=tl.float32)

    # 顺序处理 BLOCK_M 个 token
    for m_idx in tl.range(0, BLOCK_M):
        token_id = pid * BLOCK_M + m_idx
        token_in_range = token_id < num_tokens

        # 越界 token 强制走"安全分支"
        safe_token_id = tl.where(token_in_range, token_id, 0)
        mask_2d = expert_mask_2d & token_in_range

        # Load x
        x_row_ptr = x_ptr + safe_token_id * stride_xm + offs_2d * stride_xe
        x_2d = tl.load(x_row_ptr, mask=mask_2d, other=-float("inf")).to(tl.float32)

        # 1. Normalization
        if NORM_TYPE == 0:  # Softmax
            row_max = tl.max(tl.max(x_2d, axis=1), axis=0)
            x_scaled = x_2d - row_max
            exp_x = tl.exp(x_scaled)
            exp_x = tl.where(mask_2d, exp_x, 0.0)
            sum_exp = tl.sum(tl.sum(exp_x, axis=1), axis=0)
            norm_2d = exp_x / sum_exp
        else:
            norm_2d = 1.0 / (1.0 + tl.exp(-x_2d))
            norm_2d = tl.where(mask_2d, norm_2d, 0.0)

        if OUT_FLAG:
            tl.store(
                norm_out_ptr + safe_token_id * stride_nm + offs_2d * stride_ne,
                norm_2d,
                mask=mask_2d,
            )

        # 2. Add bias
        if HAS_BIAS:
            choice_2d = norm_2d + bias_2d_const
        else:
            choice_2d = norm_2d

        choice_2d = tl.where(mask_2d, choice_2d, -float("inf"))

        # 3. Group scores
        if GROUP_SELECT_MODE == 0:
            group_scores = tl.max(choice_2d, axis=1)
        else:
            g_max1 = tl.max(choice_2d, axis=1)
            is_max1 = choice_2d == g_max1[:, None]
            cand_idx = tl.where(is_max1, offs_epg[None, :], BLOCK_EPG)
            max1_idx = tl.min(cand_idx, axis=1)
            mask_exclude_max1 = offs_epg[None, :] != max1_idx[:, None]
            choice_without_max1 = tl.where(mask_exclude_max1, choice_2d, -float("inf"))
            g_max2 = tl.max(choice_without_max1, axis=1)
            group_scores = g_max1 + g_max2

        # 4. Top k_group groups
        selected_groups_mask = tl.zeros((BLOCK_G,), dtype=tl.int1)
        g_scores_work = tl.where(offs_g < group_count, group_scores, -float("inf"))

        for _ in range(K_GROUP):
            max_g_score = tl.max(g_scores_work, axis=0)
            is_max_g = g_scores_work == max_g_score
            cand_g_idx = tl.where(is_max_g, offs_g, BLOCK_G)
            best_g_idx = tl.min(cand_g_idx, axis=0)
            selected_groups_mask = tl.where(
                offs_g == best_g_idx, True, selected_groups_mask
            )
            g_scores_work = tl.where(offs_g == best_g_idx, -float("inf"), g_scores_work)

        # 5. Mask 非选中 group
        masked_choice_2d = tl.where(
            selected_groups_mask[:, None], choice_2d, -float("inf")
        )

        # 6. Top-K experts
        top_idx = tl.full((MAX_K,), -1, tl.int32)
        top_norm = tl.full((MAX_K,), 0.0, tl.float32)
        choice_work = masked_choice_2d

        for pos in range(K):
            best_score = tl.max(tl.max(choice_work, axis=1), axis=0)
            is_best = choice_work == best_score
            cand_flat = tl.where(is_best, offs_2d, num_experts)
            best_flat = tl.min(tl.min(cand_flat, axis=1), axis=0)

            pos_mask = k_axis == pos
            top_idx = tl.where(pos_mask, best_flat.to(tl.int32), top_idx)

            hit_e = offs_2d == best_flat
            best_norm = tl.max(
                tl.max(tl.where(hit_e, norm_2d, 0.0), axis=1),
                axis=0,
            )
            top_norm = tl.where(pos_mask, best_norm, top_norm)
            choice_work = tl.where(hit_e, -float("inf"), choice_work)

        # 7. Renorm + scale
        if RENORM:
            y_sum = tl.sum(tl.where(k_axis < K, top_norm, 0.0), axis=0)
            top_norm_scaled = (top_norm / (y_sum + eps)) * routed_scaling_factor
        else:
            top_norm_scaled = top_norm * routed_scaling_factor

        # 8. Store y / expert_idx
        k_mask = (k_axis < K) & token_in_range
        tl.store(
            y_ptr + safe_token_id * stride_ym + k_axis * stride_yk,
            top_norm_scaled,
            mask=k_mask,
        )
        tl.store(
            expert_idx_ptr + safe_token_id * stride_im + k_axis * stride_ik,
            top_idx,
            mask=k_mask,
        )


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
    if not x.is_npu:
        raise ValueError("x must be a npu tensor")
    if x.ndim != 2:
        raise ValueError("x must be 2D [num_tokens, num_experts]")

    num_tokens, num_experts = x.shape
    experts_per_group = num_experts // group_count

    if bias_optional is not None:
        bias_f32 = bias_optional.contiguous().to(x.dtype).to(torch.float32)
    else:
        bias_f32 = torch.empty((1,), device=x.device, dtype=torch.float32)

    x_in = x.contiguous()
    y_out = torch.empty((num_tokens, k), device=x.device, dtype=torch.float32)
    expert_idx_out = torch.empty((num_tokens, k), device=x.device, dtype=torch.int32)

    if out_flag:
        norm_out = torch.empty(
            (num_tokens, num_experts), device=x.device, dtype=torch.float32
        )
    else:
        norm_out = torch.empty((1, 1), device=x.device, dtype=torch.float32)

    block_g = 1 << (group_count - 1).bit_length()
    block_epg = 1 << (experts_per_group - 1).bit_length()
    max_k = 1 << (k - 1).bit_length()
    need_renorm = norm_type == 1

    # ----------------------------------------------------
    # 强行固定 Block Dim (Grid) = 56
    # ----------------------------------------------------
    TARGET_BLOCK_DIM = triton.runtime.driver.active.utils.get_device_properties("npu")[
        "num_vectorcore"
    ]
    grid = (TARGET_BLOCK_DIM,)
    block_m = triton.cdiv(num_tokens, TARGET_BLOCK_DIM)
    # ----------------------------------------------------

    _moe_gating_topk_fused_single_kernel[grid](
        x_in,
        bias_f32,
        y_out,
        expert_idx_out,
        norm_out,
        x_in.stride(0),
        x_in.stride(1),
        y_out.stride(0),
        y_out.stride(1),
        expert_idx_out.stride(0),
        expert_idx_out.stride(1),
        norm_out.stride(0),
        norm_out.stride(1),
        num_tokens,
        num_experts,
        group_count,
        experts_per_group,
        float(routed_scaling_factor),
        float(eps),
        block_m,
        HAS_BIAS=bias_optional is not None,
        NORM_TYPE=norm_type,
        GROUP_SELECT_MODE=group_select_mode,
        RENORM=need_renorm,
        OUT_FLAG=out_flag,
        BLOCK_G=block_g,
        BLOCK_EPG=block_epg,
        K=k,
        K_GROUP=k_group,
        MAX_K=max_k,
    )

    return y_out.to(dtype=x.dtype), expert_idx_out, (norm_out if out_flag else None)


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

    m, e = 8191, 2048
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

    # 1. Triton 运行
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

    # 2. Reference 运行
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

    # 3. NPU 官方算子运行
    # 注意: torch_npu 的 renorm 接收 int 值，通常 0 代表不开启自定义 renorm。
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

    print("=" * 60)
    print("正确性验证结果")
    print("=" * 60)
    print("【Triton vs Reference 比较】")
    print("triton vs reference idx equal:", torch.equal(idx1, idx2))
    print(
        "triton vs reference y max abs diff:",
        (y1.float() - y2.float()).abs().max().item(),
    )
    print("triton vs reference norm max abs diff:", (n1 - n2).abs().max().item())
    print()
    print("【NPU vs Reference 比较】")
    print("npu vs reference idx equal:", torch.equal(idx3, idx2))
    print(
        "npu vs reference y max abs diff:", (y3.float() - y2.float()).abs().max().item()
    )
    print("npu vs reference norm max abs diff:", (n3 - n2).abs().max().item())
    print()
    print("【Triton vs NPU 比较】")
    print("triton vs npu idx equal:", torch.equal(idx1, idx3))
    print("triton vs npu y max abs diff:", (y1.float() - y3.float()).abs().max().item())
    print("triton vs npu norm max abs diff:", (n1 - n3).abs().max().item())
