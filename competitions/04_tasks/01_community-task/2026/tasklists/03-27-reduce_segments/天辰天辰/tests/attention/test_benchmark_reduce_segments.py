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

import math
from collections import namedtuple

import pytest
import torch
import triton

from attention.reduce_segments import reduce_segments_fwd
from utils import Benchmark, OpType

DEVICE = "npu"

SetupInputs = namedtuple(
    "SetupInputs",
    [
        "output",
        "segm_output",
        "segm_max",
        "segm_expsum",
        "seq_lens",
        "query_start_len",
    ],
)


def _make_query_start_len(seq_lens: torch.Tensor) -> torch.Tensor:
    num_seqs = seq_lens.shape[0]
    query_start_len = torch.zeros(
        num_seqs + 1, dtype=torch.int32, device=seq_lens.device
    )
    for i in range(num_seqs):
        query_start_len[i + 1] = query_start_len[i] + 1
    return query_start_len


def _compute_segment_metadata(
    seq_len,
    num_segments_per_seq,
    tile_size,
    head_size,
    head_size_padded,
    dtype,
    device,
):
    num_segments = num_segments_per_seq
    tiles_per_segment = math.ceil(seq_len / (num_segments * tile_size))
    act_num_segments = math.ceil(seq_len / (tiles_per_segment * tile_size))

    torch.manual_seed(42)
    seg_max = torch.full(
        (num_segments_per_seq,), float("-inf"), dtype=torch.float32, device=device
    )
    seg_expsum = torch.zeros(num_segments_per_seq, dtype=torch.float32, device=device)
    seg_out = torch.zeros(
        num_segments_per_seq, head_size_padded, dtype=dtype, device=device
    )

    for seg_idx in range(act_num_segments):
        seg_max[seg_idx] = (
            torch.randn(1, dtype=torch.float32, device=device).item() * 2.0
        )
        seg_expsum[seg_idx] = (
            torch.rand(1, dtype=torch.float32, device=device).item() * 10.0 + 0.1
        )
        seg_out[seg_idx, :head_size] = torch.randn(
            head_size, dtype=dtype, device=device
        )

    return seg_max, seg_expsum, seg_out


def _torch_reduce_segments_ref(
    segm_output,
    segm_max,
    segm_expsum,
    seq_lens,
    query_start_len,
    num_seqs,
    num_query_heads,
    head_size,
    tile_size,
    block_q,
    num_segments_per_seq,
    head_size_padded,
):
    num_tokens = segm_output.shape[0]
    output = torch.zeros(
        num_tokens,
        num_query_heads,
        head_size,
        dtype=segm_output.dtype,
        device=segm_output.device,
    )

    for token_idx in range(num_tokens):
        lo, hi = 0, num_seqs
        while lo < hi:
            mid = (lo + hi) // 2
            if query_start_len[mid].item() <= token_idx:
                lo = mid + 1
            else:
                hi = mid
        seq_idx = lo - 1

        seq_len = seq_lens[seq_idx].item()
        num_segments = num_segments_per_seq
        tiles_per_segment = math.ceil(seq_len / (num_segments * tile_size))
        act_num_segments = math.ceil(seq_len / (tiles_per_segment * tile_size))

        for head_idx in range(num_query_heads):
            seg_max = segm_max[token_idx, head_idx, :act_num_segments].float()
            overall_max = seg_max.max()

            seg_expsum = segm_expsum[token_idx, head_idx, :act_num_segments].float()
            seg_expsum = seg_expsum * torch.exp(seg_max - overall_max)
            overall_expsum = seg_expsum.sum()

            seg_out = segm_output[
                token_idx, head_idx, :act_num_segments, :head_size
            ].float()
            seg_out = seg_out * torch.exp(seg_max - overall_max)[:, None]
            acc_sum = seg_out.sum(dim=0)

            if overall_expsum == 0.0:
                acc = torch.zeros_like(acc_sum)
            else:
                acc = acc_sum / overall_expsum

            output[token_idx, head_idx, :] = acc.to(segm_output.dtype)

    return output


def _setup_inputs(
    dtype,
    num_seqs,
    num_query_heads,
    head_size,
    num_segments_per_seq,
    seq_lens_list,
    tile_size,
):
    head_size_padded = triton.next_power_of_2(head_size)
    num_tokens = num_seqs

    seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32, device=DEVICE)
    query_start_len = _make_query_start_len(seq_lens)

    segm_max = torch.zeros(
        num_tokens,
        num_query_heads,
        num_segments_per_seq,
        dtype=torch.float32,
        device=DEVICE,
    )
    segm_expsum = torch.zeros(
        num_tokens,
        num_query_heads,
        num_segments_per_seq,
        dtype=torch.float32,
        device=DEVICE,
    )
    segm_output = torch.zeros(
        num_tokens,
        num_query_heads,
        num_segments_per_seq,
        head_size_padded,
        dtype=dtype,
        device=DEVICE,
    )
    output = torch.zeros(
        num_tokens,
        num_query_heads,
        head_size,
        dtype=dtype,
        device=DEVICE,
    )

    for seq_idx in range(num_seqs):
        seq_len = seq_lens_list[seq_idx]
        token_idx = seq_idx
        for head_idx in range(num_query_heads):
            s_max, s_expsum, s_out = _compute_segment_metadata(
                seq_len,
                num_segments_per_seq,
                tile_size,
                head_size,
                head_size_padded,
                dtype,
                DEVICE,
            )
            segm_max[token_idx, head_idx, :] = s_max
            segm_expsum[token_idx, head_idx, :] = s_expsum
            segm_output[token_idx, head_idx, :, :] = s_out

    return SetupInputs(
        output, segm_output, segm_max, segm_expsum, seq_lens, query_start_len
    )


@pytest.mark.parametrize("dtype", [torch.float16])
@pytest.mark.parametrize("num_seqs", [4])
@pytest.mark.parametrize("num_query_heads", [8])
@pytest.mark.parametrize("head_size", [128])
@pytest.mark.parametrize("num_segments_per_seq", [4])
@pytest.mark.parametrize("seq_lens_list", [[32, 64, 128, 256]])
@pytest.mark.xdist_group("benchmark")
def test_benchmark_reduce_segments(
    dtype,
    num_seqs,
    num_query_heads,
    head_size,
    num_segments_per_seq,
    seq_lens_list,
):
    """Benchmark reduce_segments: typical inference scenario."""
    tile_size = 16
    block_q = 1

    inputs = _setup_inputs(
        dtype,
        num_seqs,
        num_query_heads,
        head_size,
        num_segments_per_seq,
        seq_lens_list,
        tile_size,
    )
    output, segm_output, segm_max, segm_expsum, seq_lens, query_start_len = inputs

    # Verify correctness first
    head_size_padded = triton.next_power_of_2(head_size)
    # Run Triton kernel first to populate output
    reduce_segments_fwd(
        output=output,
        segm_output=segm_output,
        segm_max=segm_max,
        segm_expsum=segm_expsum,
        seq_lens=seq_lens,
        query_start_len=query_start_len,
        num_seqs=num_seqs,
        num_query_heads=num_query_heads,
        head_size=head_size,
        tile_size=tile_size,
        block_q=block_q,
        num_segments_per_seq=num_segments_per_seq,
    )
    ref_output = _torch_reduce_segments_ref(
        segm_output,
        segm_max,
        segm_expsum,
        seq_lens,
        query_start_len,
        num_seqs,
        num_query_heads,
        head_size,
        tile_size,
        block_q,
        num_segments_per_seq,
        head_size_padded,
    )
    torch.testing.assert_close(output, ref_output, atol=1e-3, rtol=1e-3)

    def triton_op():
        reduce_segments_fwd(
            output=output,
            segm_output=segm_output,
            segm_max=segm_max,
            segm_expsum=segm_expsum,
            seq_lens=seq_lens,
            query_start_len=query_start_len,
            num_seqs=num_seqs,
            num_query_heads=num_query_heads,
            head_size=head_size,
            tile_size=tile_size,
            block_q=block_q,
            num_segments_per_seq=num_segments_per_seq,
        )

    def torch_op():
        _ = _torch_reduce_segments_ref(
            segm_output,
            segm_max,
            segm_expsum,
            seq_lens,
            query_start_len,
            num_seqs,
            num_query_heads,
            head_size,
            tile_size,
            block_q,
            num_segments_per_seq,
            head_size_padded,
        )

    benchmark = Benchmark(
        triton_op=triton_op,
        torch_op=torch_op,
        op_type=OpType.OTHER,
    )
    benchmark.run()


@pytest.mark.parametrize("dtype", [torch.float16])
@pytest.mark.parametrize("num_seqs", [1])
@pytest.mark.parametrize("num_query_heads", [8])
@pytest.mark.parametrize("head_size", [128])
@pytest.mark.parametrize("num_segments_per_seq", [4])
@pytest.mark.parametrize("seq_lens_list", [[256]])
@pytest.mark.xdist_group("benchmark")
def test_benchmark_reduce_segments_single_seq(
    dtype,
    num_seqs,
    num_query_heads,
    head_size,
    num_segments_per_seq,
    seq_lens_list,
):
    """Benchmark reduce_segments: single sequence long text scenario."""
    tile_size = 16
    block_q = 1

    inputs = _setup_inputs(
        dtype,
        num_seqs,
        num_query_heads,
        head_size,
        num_segments_per_seq,
        seq_lens_list,
        tile_size,
    )
    output, segm_output, segm_max, segm_expsum, seq_lens, query_start_len = inputs

    head_size_padded = triton.next_power_of_2(head_size)

    def triton_op():
        reduce_segments_fwd(
            output=output,
            segm_output=segm_output,
            segm_max=segm_max,
            segm_expsum=segm_expsum,
            seq_lens=seq_lens,
            query_start_len=query_start_len,
            num_seqs=num_seqs,
            num_query_heads=num_query_heads,
            head_size=head_size,
            tile_size=tile_size,
            block_q=block_q,
            num_segments_per_seq=num_segments_per_seq,
        )

    def torch_op():
        _ = _torch_reduce_segments_ref(
            segm_output,
            segm_max,
            segm_expsum,
            seq_lens,
            query_start_len,
            num_seqs,
            num_query_heads,
            head_size,
            tile_size,
            block_q,
            num_segments_per_seq,
            head_size_padded,
        )

    benchmark = Benchmark(
        triton_op=triton_op,
        torch_op=torch_op,
        op_type=OpType.OTHER,
    )
    benchmark.run()


@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("num_seqs", [4])
@pytest.mark.parametrize("num_query_heads", [8])
@pytest.mark.parametrize("head_size", [128])
@pytest.mark.parametrize("num_segments_per_seq", [4])
@pytest.mark.parametrize("seq_lens_list", [[32, 64, 128, 256]])
@pytest.mark.xdist_group("benchmark")
def test_benchmark_reduce_segments_bf16(
    dtype,
    num_seqs,
    num_query_heads,
    head_size,
    num_segments_per_seq,
    seq_lens_list,
):
    """Benchmark reduce_segments: bf16 inference scenario."""
    tile_size = 16
    block_q = 1

    inputs = _setup_inputs(
        dtype,
        num_seqs,
        num_query_heads,
        head_size,
        num_segments_per_seq,
        seq_lens_list,
        tile_size,
    )
    output, segm_output, segm_max, segm_expsum, seq_lens, query_start_len = inputs

    head_size_padded = triton.next_power_of_2(head_size)

    def triton_op():
        reduce_segments_fwd(
            output=output,
            segm_output=segm_output,
            segm_max=segm_max,
            segm_expsum=segm_expsum,
            seq_lens=seq_lens,
            query_start_len=query_start_len,
            num_seqs=num_seqs,
            num_query_heads=num_query_heads,
            head_size=head_size,
            tile_size=tile_size,
            block_q=block_q,
            num_segments_per_seq=num_segments_per_seq,
        )

    def torch_op():
        _ = _torch_reduce_segments_ref(
            segm_output,
            segm_max,
            segm_expsum,
            seq_lens,
            query_start_len,
            num_seqs,
            num_query_heads,
            head_size,
            tile_size,
            block_q,
            num_segments_per_seq,
            head_size_padded,
        )

    benchmark = Benchmark(
        triton_op=triton_op,
        torch_op=torch_op,
        op_type=OpType.OTHER,
    )
    benchmark.run()
