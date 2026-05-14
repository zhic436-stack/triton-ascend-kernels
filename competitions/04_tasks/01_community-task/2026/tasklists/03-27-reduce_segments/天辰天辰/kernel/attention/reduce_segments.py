# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

# modify from: https://github.com/vllm-project/vllm/blob/main/vllm/v1/attention/ops/triton_unified_attention.py

import torch
import triton
import triton.language as tl


@triton.jit
def _cdiv_fn(a, b):
    return (a + b - 1) // b


@triton.jit
def _find_seq_idx(
    query_start_len_ptr,
    query_token_idx,
    num_seqs,
    BLOCK_Q: tl.constexpr,
    is_decoding: tl.constexpr,
):
    """Binary search to find the sequence index for a given query token index."""
    if is_decoding:
        return query_token_idx % num_seqs

    # Binary search to find sequence index
    # Use scalar lo/hi, but need to handle loop without break
    # Calculate required iterations: ceil(log2(num_seqs))
    # For num_seqs up to 2^32, we need at most 32 iterations
    num_iterations = 32
    if num_seqs > 0:
        # Compute ceil(log2(num_seqs)) using bit manipulation
        # Find the position of the highest set bit
        temp = num_seqs - 1
        num_iterations = 0
        while temp > 0:
            temp = temp >> 1
            num_iterations = num_iterations + 1

    lo = 0
    hi = num_seqs
    for _ in range(0, num_iterations):
        # Compute mid and load value
        mid = (lo + hi) // 2
        # Load with mask to avoid out-of-bounds
        val = tl.load(
            query_start_len_ptr + mid, mask=mid < num_seqs, other=num_seqs * 2
        )
        # Update lo/hi based on comparison
        # Use conditional logic without break
        lo_new = mid + 1 if val <= query_token_idx else lo
        hi_new = mid if val > query_token_idx else hi
        # Only apply updates if lo < hi (search not complete)
        if lo < hi:
            lo = lo_new
            hi = hi_new
    return lo - 1


@triton.jit
def _reduce_segments_kernel(
    output_ptr,
    segm_output_ptr,
    segm_max_ptr,
    segm_expsum_ptr,
    seq_lens_ptr,
    num_seqs,
    num_query_heads: tl.constexpr,
    out_scale_inv,
    output_stride_0: tl.int64,
    output_stride_1: tl.int64,
    TILE_SIZE: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    HEAD_SIZE_PADDED: tl.constexpr,
    query_start_len_ptr,
    BLOCK_Q: tl.constexpr,
    NUM_SEGMENTS_PER_SEQ: tl.constexpr,
    USE_FP8: tl.constexpr,
    FP8_MIN: tl.constexpr = -448.0,
    FP8_MAX: tl.constexpr = 448.0,
):
    """Reduce segments kernel for unified attention.

    Each program handles one (query_token, query_head) pair,
    performing Online Softmax reduction across all segments.
    """
    query_token_idx = tl.program_id(0)
    query_head_idx = tl.program_id(1)

    # Find which sequence this query token belongs to
    is_decoding = BLOCK_Q == 1
    seq_idx = _find_seq_idx(
        query_start_len_ptr, query_token_idx, num_seqs, BLOCK_Q, is_decoding
    )

    # Load sequence length for this particular sequence
    seq_len = tl.load(seq_lens_ptr + seq_idx)

    # Number of segments for this particular sequence
    num_segments = NUM_SEGMENTS_PER_SEQ
    tiles_per_segment = _cdiv_fn(seq_len, num_segments * TILE_SIZE)

    # Create masks for subsequent loads
    act_num_segments = _cdiv_fn(seq_len, tiles_per_segment * TILE_SIZE)
    segm_mask = tl.arange(0, NUM_SEGMENTS_PER_SEQ) < tl.full(
        [NUM_SEGMENTS_PER_SEQ], act_num_segments, dtype=tl.int32
    )
    dim_mask = tl.where(tl.arange(0, HEAD_SIZE_PADDED) < HEAD_SIZE, 1, 0).to(tl.int1)

    # Load segment maxima
    segm_offset = (
        query_token_idx.to(tl.int64) * (num_query_heads * NUM_SEGMENTS_PER_SEQ)
        + query_head_idx * NUM_SEGMENTS_PER_SEQ
        + tl.arange(0, NUM_SEGMENTS_PER_SEQ)
    )
    segm_max = tl.load(segm_max_ptr + segm_offset, mask=segm_mask, other=float("-inf"))
    overall_max = tl.max(segm_max)

    # Load and rescale segment exp sums
    segm_expsum = tl.load(segm_expsum_ptr + segm_offset, mask=segm_mask, other=0.0)
    segm_expsum = segm_expsum * tl.exp(segm_max - overall_max)
    overall_expsum = tl.sum(segm_expsum)

    # Load, rescale, and add segment attention outputs
    segm_output_offset = (
        query_token_idx.to(tl.int64)
        * (num_query_heads * NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED)
        + query_head_idx * (NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED)
        + tl.arange(0, NUM_SEGMENTS_PER_SEQ)[:, None] * HEAD_SIZE_PADDED
        + tl.arange(0, HEAD_SIZE_PADDED)[None, :]
    )
    segm_output = tl.load(
        segm_output_ptr + segm_output_offset,
        mask=segm_mask[:, None] & dim_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    segm_output = segm_output * tl.exp(segm_max - overall_max)[:, None]
    acc_sum = tl.sum(segm_output, axis=0)

    # Safely divide by overall_expsum, returning 0.0 if overall_expsum is 0
    acc = tl.where(overall_expsum == 0.0, 0.0, acc_sum / overall_expsum)

    # Optional FP8 quantization
    if USE_FP8:
        acc = acc * tl.load(out_scale_inv)
        acc = tl.clamp(acc, FP8_MIN, FP8_MAX)

    # Write result
    output_offset = (
        query_token_idx * output_stride_0
        + query_head_idx * output_stride_1
        + tl.arange(0, HEAD_SIZE_PADDED)
    )
    tl.store(output_ptr + output_offset, acc, mask=dim_mask)


def reduce_segments_fwd(
    output: torch.Tensor,
    segm_output: torch.Tensor,
    segm_max: torch.Tensor,
    segm_expsum: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_len: torch.Tensor,
    num_seqs: int,
    num_query_heads: int,
    head_size: int,
    tile_size: int,
    block_q: int,
    num_segments_per_seq: int,
    use_fp8: bool = False,
    out_scale_inv: torch.Tensor = None,
) -> None:
    """Reduce segments forward.

    Merges per-segment attention outputs into a single output using
    Online Softmax reduction across segments.

    Args:
        output: Output tensor [num_tokens, num_query_heads, head_size]
        segm_output: Per-segment attention outputs
            [num_tokens, num_query_heads, num_segments_per_seq, head_size_padded]
        segm_max: Per-segment max values
            [num_tokens, num_query_heads, num_segments_per_seq]
        segm_expsum: Per-segment exp sum values
            [num_tokens, num_query_heads, num_segments_per_seq]
        seq_lens: Sequence lengths [num_seqs]
        query_start_len: Query start positions (prefix sum) [num_seqs+1]
        num_seqs: Number of sequences in the batch
        num_query_heads: Number of query heads
        head_size: Head dimension (must be power of 2)
        tile_size: KV tile size
        block_q: Query block size (1 for decoding)
        num_segments_per_seq: Number of segments per sequence
        use_fp8: Whether to apply FP8 quantization to output
        out_scale_inv: FP8 output scale inverse (required if use_fp8=True)
    """
    HEAD_SIZE_PADDED = triton.next_power_of_2(head_size)

    num_tokens = output.shape[0]

    grid = (num_tokens, num_query_heads)

    # FP8 min/max constants for e4m3fn
    FP8_MIN = -448.0
    FP8_MAX = 448.0

    _reduce_segments_kernel[grid](
        output,
        segm_output,
        segm_max,
        segm_expsum,
        seq_lens,
        num_seqs,
        num_query_heads=num_query_heads,
        out_scale_inv=out_scale_inv,
        output_stride_0=output.stride(0),
        output_stride_1=output.stride(1),
        TILE_SIZE=tile_size,
        HEAD_SIZE=head_size,
        HEAD_SIZE_PADDED=HEAD_SIZE_PADDED,
        query_start_len_ptr=query_start_len,
        BLOCK_Q=block_q,
        NUM_SEGMENTS_PER_SEQ=num_segments_per_seq,
        USE_FP8=use_fp8,
        FP8_MIN=FP8_MIN,
        FP8_MAX=FP8_MAX,
    )
