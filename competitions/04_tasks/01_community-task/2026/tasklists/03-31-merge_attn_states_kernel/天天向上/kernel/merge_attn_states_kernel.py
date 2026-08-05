# SPDX-License-Identifier: AGPL-3.0-only

import torch
import triton
import triton.language as tl


@triton.jit
def _merge_attn_states_kernel_1d(
    output,
    output_lse,
    prefix_output,
    prefix_lse,
    suffix_output,
    suffix_lse,
    prefix_head_stride,
    output_head_stride,
    HEAD_SIZE: tl.constexpr,
    PADDED_HEAD_SIZE: tl.constexpr,
    OUTPUT_LSE: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    NUM_TOKENS: tl.constexpr,
):
    pid = tl.program_id(0)

    token_idx = pid // NUM_HEADS
    head_idx = pid % NUM_HEADS

    p_lse = tl.load(prefix_lse + head_idx * NUM_TOKENS + token_idx)
    s_lse = tl.load(suffix_lse + head_idx * NUM_TOKENS + token_idx)

    p_lse = tl.where(p_lse == float("inf"), float("-inf"), p_lse)
    s_lse = tl.where(s_lse == float("inf"), float("-inf"), s_lse)

    max_lse = tl.where(p_lse > s_lse, p_lse, s_lse)
    p_se = tl.exp(p_lse - max_lse)
    s_se = tl.exp(s_lse - max_lse)
    out_se = p_se + s_se

    if OUTPUT_LSE:
        out_lse = tl.log(out_se) + max_lse
        tl.store(output_lse + head_idx * NUM_TOKENS + token_idx, out_lse)

    head_arange = tl.arange(0, PADDED_HEAD_SIZE)
    head_mask = head_arange < HEAD_SIZE

    prefix_base = (
        token_idx * NUM_HEADS * prefix_head_stride + head_idx * prefix_head_stride
    )
    output_base = (
        token_idx * NUM_HEADS * output_head_stride + head_idx * output_head_stride
    )

    p_out = tl.load(
        prefix_output + prefix_base + head_arange,
        mask=head_mask,
        other=0.0,
    )
    s_out = tl.load(
        suffix_output + prefix_base + head_arange,
        mask=head_mask,
        other=0.0,
    )

    p_scale = p_se / out_se
    s_scale = s_se / out_se
    out = p_out * p_scale + s_out * s_scale

    tl.store(
        output + output_base + head_arange,
        out,
        mask=head_mask,
    )


@triton.jit
def _merge_attn_states_kernel_grouped(
    output,
    output_lse,
    prefix_output,
    prefix_lse,
    suffix_output,
    suffix_lse,
    prefix_head_stride,
    output_head_stride,
    HEAD_SIZE: tl.constexpr,
    PADDED_HEAD_SIZE: tl.constexpr,
    OUTPUT_LSE: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    NUM_TOKENS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    total = NUM_TOKENS * NUM_HEADS
    head_arange = tl.arange(0, PADDED_HEAD_SIZE)
    head_mask = head_arange < HEAD_SIZE

    for i in tl.range(0, GROUP_SIZE, num_stages=4, loop_unroll_factor=4):
        idx = pid * GROUP_SIZE + i
        valid_mask = idx < total
        token_idx = tl.where(valid_mask, idx // NUM_HEADS, 0)
        head_idx = tl.where(valid_mask, idx % NUM_HEADS, 0)

        p_lse = tl.load(
            prefix_lse + head_idx * NUM_TOKENS + token_idx,
            mask=valid_mask,
            other=float("-inf"),
        )
        s_lse = tl.load(
            suffix_lse + head_idx * NUM_TOKENS + token_idx,
            mask=valid_mask,
            other=float("-inf"),
        )

        p_lse = tl.where(p_lse == float("inf"), float("-inf"), p_lse)
        s_lse = tl.where(s_lse == float("inf"), float("-inf"), s_lse)

        max_lse = tl.where(p_lse > s_lse, p_lse, s_lse)
        p_se = tl.exp(p_lse - max_lse)
        s_se = tl.exp(s_lse - max_lse)
        out_se = p_se + s_se

        if OUTPUT_LSE:
            out_lse = tl.log(out_se) + max_lse
            tl.store(
                output_lse + head_idx * NUM_TOKENS + token_idx, out_lse, mask=valid_mask
            )

        vec_mask = head_mask & valid_mask
        p_out = tl.load(
            prefix_output
            + token_idx * NUM_HEADS * prefix_head_stride
            + head_idx * prefix_head_stride
            + head_arange,
            mask=vec_mask,
            other=0.0,
        )
        s_out = tl.load(
            suffix_output
            + token_idx * NUM_HEADS * prefix_head_stride
            + head_idx * prefix_head_stride
            + head_arange,
            mask=vec_mask,
            other=0.0,
        )

        p_scale = p_se / out_se
        s_scale = s_se / out_se
        out = p_out * p_scale + s_out * s_scale
        tl.store(
            output
            + token_idx * NUM_HEADS * output_head_stride
            + head_idx * output_head_stride
            + head_arange,
            out,
            mask=vec_mask,
        )


NUM_VECTOR_CORES = 40


def launch_merge_attn_states_kernel(input_data):
    num_tokens = input_data["num_tokens"]
    num_heads = input_data["NUM_HEADS"]
    total = num_tokens * num_heads
    kernel_args = {k: v for k, v in input_data.items() if k != "num_tokens"}

    if total <= NUM_VECTOR_CORES:
        grid = (total,)
        _merge_attn_states_kernel_1d[grid](**kernel_args)
    else:
        group_size = (total + NUM_VECTOR_CORES - 1) // NUM_VECTOR_CORES
        num_programs = (total + group_size - 1) // group_size
        grid = (num_programs,)
        kernel_args["GROUP_SIZE"] = group_size
        _merge_attn_states_kernel_grouped[grid](**kernel_args)
    return
