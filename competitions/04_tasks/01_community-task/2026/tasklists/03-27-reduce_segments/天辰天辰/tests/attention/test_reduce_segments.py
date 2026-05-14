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

import pytest
import torch
import triton

from attention.reduce_segments import reduce_segments_fwd

DEVICE = "npu"


def _torch_reduce_segments_ref(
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
    head_size_padded: int,
    use_fp8: bool = False,
    out_scale_inv: torch.Tensor = None,
):
    """PyTorch reference implementation for reduce_segments."""
    num_tokens = segm_output.shape[0]
    output = torch.zeros(
        num_tokens,
        num_query_heads,
        head_size,
        dtype=segm_output.dtype,
        device=segm_output.device,
    )

    for token_idx in range(num_tokens):
        # Find sequence index via binary search on query_start_len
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
            # Load segment maxima
            seg_max = segm_max[token_idx, head_idx, :act_num_segments].float()
            overall_max = seg_max.max()

            # Load and rescale segment exp sums
            seg_expsum = segm_expsum[token_idx, head_idx, :act_num_segments].float()
            seg_expsum = seg_expsum * torch.exp(seg_max - overall_max)
            overall_expsum = seg_expsum.sum()

            # Load, rescale, and sum segment outputs
            seg_out = segm_output[
                token_idx, head_idx, :act_num_segments, :head_size
            ].float()
            seg_out = seg_out * torch.exp(seg_max - overall_max)[:, None]
            acc_sum = seg_out.sum(dim=0)

            # Safe division
            if overall_expsum == 0.0:
                acc = torch.zeros_like(acc_sum)
            else:
                acc = acc_sum / overall_expsum

            # Optional FP8 quantization
            if use_fp8 and out_scale_inv is not None:
                acc = acc * out_scale_inv.item()
                acc = torch.clamp(acc, -448.0, 448.0)

            output[token_idx, head_idx, :] = acc.to(segm_output.dtype)

    return output


def _make_query_start_len(seq_lens: torch.Tensor) -> torch.Tensor:
    """Create query_start_len (prefix sum) from seq_lens."""
    # For decoding: each seq has 1 query token
    # query_start_len[i] = sum of query tokens for seq 0..i-1
    # For simplicity, assume 1 query token per sequence (decoding mode)
    num_seqs = seq_lens.shape[0]
    query_start_len = torch.zeros(
        num_seqs + 1, dtype=torch.int32, device=seq_lens.device
    )
    for i in range(num_seqs):
        query_start_len[i + 1] = query_start_len[i] + 1
    return query_start_len


def _compute_segment_metadata(
    seq_len: int,
    num_segments_per_seq: int,
    tile_size: int,
    head_size: int,
    head_size_padded: int,
    num_query_heads: int,
    dtype: torch.dtype,
    device: str,
):
    """Compute segment max, expsum, and output for a single sequence."""
    num_segments = num_segments_per_seq
    tiles_per_segment = math.ceil(seq_len / (num_segments * tile_size))
    act_num_segments = math.ceil(seq_len / (tiles_per_segment * tile_size))

    # Generate random segment data
    torch.manual_seed(42)
    seg_max = torch.full(
        (num_segments_per_seq,), float("-inf"), dtype=torch.float32, device=device
    )
    seg_expsum = torch.zeros(num_segments_per_seq, dtype=torch.float32, device=device)
    seg_out = torch.zeros(
        num_segments_per_seq, head_size_padded, dtype=dtype, device=device
    )

    for seg_idx in range(act_num_segments):
        # Random max value for this segment
        seg_max[seg_idx] = (
            torch.randn(1, dtype=torch.float32, device=device).item() * 2.0
        )
        # Random exp sum (positive)
        seg_expsum[seg_idx] = (
            torch.rand(1, dtype=torch.float32, device=device).item() * 10.0 + 0.1
        )
        # Random output for this segment
        seg_out[seg_idx, :head_size] = torch.randn(
            head_size, dtype=dtype, device=device
        )

    return seg_max, seg_expsum, seg_out


class TestReduceSegments:
    @pytest.fixture
    def dtype(self, request):
        yield request.param

    @pytest.fixture
    def num_seqs(self, request):
        yield request.param

    @pytest.fixture
    def num_query_heads(self, request):
        yield request.param

    @pytest.fixture
    def head_size(self, request):
        yield request.param

    @pytest.fixture
    def num_segments_per_seq(self, request):
        yield request.param

    @pytest.fixture
    def seq_lens_list(self, request):
        yield request.param

    @pytest.fixture
    def tile_size(self):
        yield 16

    @pytest.fixture
    def block_q(self):
        yield 1  # decoding mode

    @pytest.mark.parametrize("dtype", [torch.float16], indirect=True)
    @pytest.mark.parametrize("num_seqs", [1], indirect=True)
    @pytest.mark.parametrize("num_query_heads", [8], indirect=True)
    @pytest.mark.parametrize("head_size", [128], indirect=True)
    @pytest.mark.parametrize("num_segments_per_seq", [4], indirect=True)
    @pytest.mark.parametrize("seq_lens_list", [[128]], indirect=True)
    def test_accuracy_reduce_segments_basic(
        self,
        dtype,
        num_seqs,
        num_query_heads,
        head_size,
        num_segments_per_seq,
        seq_lens_list,
        tile_size,
        block_q,
    ):
        """Test basic single sequence scenario."""
        self._run_test(
            dtype,
            num_seqs,
            num_query_heads,
            head_size,
            num_segments_per_seq,
            seq_lens_list,
            tile_size,
            block_q,
        )

    @pytest.mark.parametrize("dtype", [torch.float16], indirect=True)
    @pytest.mark.parametrize("num_seqs", [4], indirect=True)
    @pytest.mark.parametrize("num_query_heads", [8], indirect=True)
    @pytest.mark.parametrize("head_size", [128], indirect=True)
    @pytest.mark.parametrize("num_segments_per_seq", [4], indirect=True)
    @pytest.mark.parametrize("seq_lens_list", [[32, 64, 128, 256]], indirect=True)
    def test_accuracy_reduce_segments_multi_seq(
        self,
        dtype,
        num_seqs,
        num_query_heads,
        head_size,
        num_segments_per_seq,
        seq_lens_list,
        tile_size,
        block_q,
    ):
        """Test multi-sequence variable length scenario."""
        self._run_test(
            dtype,
            num_seqs,
            num_query_heads,
            head_size,
            num_segments_per_seq,
            seq_lens_list,
            tile_size,
            block_q,
        )

    @pytest.mark.parametrize("dtype", [torch.float16], indirect=True)
    @pytest.mark.parametrize("num_seqs", [4], indirect=True)
    @pytest.mark.parametrize("num_query_heads", [8], indirect=True)
    @pytest.mark.parametrize("head_size", [64], indirect=True)
    @pytest.mark.parametrize("num_segments_per_seq", [2], indirect=True)
    @pytest.mark.parametrize("seq_lens_list", [[16, 32, 64, 128]], indirect=True)
    def test_accuracy_reduce_segments_small_head(
        self,
        dtype,
        num_seqs,
        num_query_heads,
        head_size,
        num_segments_per_seq,
        seq_lens_list,
        tile_size,
        block_q,
    ):
        """Test small head dimension scenario."""
        self._run_test(
            dtype,
            num_seqs,
            num_query_heads,
            head_size,
            num_segments_per_seq,
            seq_lens_list,
            tile_size,
            block_q,
        )

    @pytest.mark.parametrize("dtype", [torch.float32], indirect=True)
    @pytest.mark.parametrize("num_seqs", [2], indirect=True)
    @pytest.mark.parametrize("num_query_heads", [4], indirect=True)
    @pytest.mark.parametrize("head_size", [128], indirect=True)
    @pytest.mark.parametrize("num_segments_per_seq", [4], indirect=True)
    @pytest.mark.parametrize("seq_lens_list", [[64, 128]], indirect=True)
    def test_accuracy_reduce_segments_fp32(
        self,
        dtype,
        num_seqs,
        num_query_heads,
        head_size,
        num_segments_per_seq,
        seq_lens_list,
        tile_size,
        block_q,
    ):
        """Test fp32 precision scenario."""
        self._run_test(
            dtype,
            num_seqs,
            num_query_heads,
            head_size,
            num_segments_per_seq,
            seq_lens_list,
            tile_size,
            block_q,
        )

    @pytest.mark.parametrize("dtype", [torch.bfloat16], indirect=True)
    @pytest.mark.parametrize("num_seqs", [2], indirect=True)
    @pytest.mark.parametrize("num_query_heads", [8], indirect=True)
    @pytest.mark.parametrize("head_size", [128], indirect=True)
    @pytest.mark.parametrize("num_segments_per_seq", [4], indirect=True)
    @pytest.mark.parametrize("seq_lens_list", [[64, 128]], indirect=True)
    def test_accuracy_reduce_segments_bf16(
        self,
        dtype,
        num_seqs,
        num_query_heads,
        head_size,
        num_segments_per_seq,
        seq_lens_list,
        tile_size,
        block_q,
    ):
        """Test bf16 precision scenario."""
        self._run_test(
            dtype,
            num_seqs,
            num_query_heads,
            head_size,
            num_segments_per_seq,
            seq_lens_list,
            tile_size,
            block_q,
        )

    @pytest.mark.parametrize("dtype", [torch.float16], indirect=True)
    @pytest.mark.parametrize("num_seqs", [1], indirect=True)
    @pytest.mark.parametrize("num_query_heads", [8], indirect=True)
    @pytest.mark.parametrize("head_size", [256], indirect=True)
    @pytest.mark.parametrize("num_segments_per_seq", [8], indirect=True)
    @pytest.mark.parametrize("seq_lens_list", [[512]], indirect=True)
    def test_accuracy_reduce_segments_large(
        self,
        dtype,
        num_seqs,
        num_query_heads,
        head_size,
        num_segments_per_seq,
        seq_lens_list,
        tile_size,
        block_q,
    ):
        """Test large head dimension with many segments."""
        self._run_test(
            dtype,
            num_seqs,
            num_query_heads,
            head_size,
            num_segments_per_seq,
            seq_lens_list,
            tile_size,
            block_q,
        )

    @pytest.mark.parametrize("dtype", [torch.float16], indirect=True)
    @pytest.mark.parametrize("num_seqs", [8], indirect=True)
    @pytest.mark.parametrize("num_query_heads", [16], indirect=True)
    @pytest.mark.parametrize("head_size", [128], indirect=True)
    @pytest.mark.parametrize("num_segments_per_seq", [4], indirect=True)
    @pytest.mark.parametrize(
        "seq_lens_list", [[16, 32, 64, 128, 256, 32, 64, 128]], indirect=True
    )
    def test_accuracy_reduce_segments_many_seqs(
        self,
        dtype,
        num_seqs,
        num_query_heads,
        head_size,
        num_segments_per_seq,
        seq_lens_list,
        tile_size,
        block_q,
    ):
        """Test many sequences scenario."""
        self._run_test(
            dtype,
            num_seqs,
            num_query_heads,
            head_size,
            num_segments_per_seq,
            seq_lens_list,
            tile_size,
            block_q,
        )

    def _run_test(
        self,
        dtype,
        num_seqs,
        num_query_heads,
        head_size,
        num_segments_per_seq,
        seq_lens_list,
        tile_size,
        block_q,
    ):
        """Common test runner."""
        head_size_padded = triton.next_power_of_2(head_size)
        num_tokens = num_seqs  # decoding mode: 1 query token per sequence

        seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32, device=DEVICE)
        query_start_len = _make_query_start_len(seq_lens)

        # Allocate tensors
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

        # Fill with per-sequence segment data
        for seq_idx in range(num_seqs):
            seq_len = seq_lens_list[seq_idx]
            token_idx = seq_idx  # decoding: token_idx == seq_idx
            for head_idx in range(num_query_heads):
                s_max, s_expsum, s_out = _compute_segment_metadata(
                    seq_len,
                    num_segments_per_seq,
                    tile_size,
                    head_size,
                    head_size_padded,
                    num_query_heads,
                    dtype,
                    DEVICE,
                )
                segm_max[token_idx, head_idx, :] = s_max
                segm_expsum[token_idx, head_idx, :] = s_expsum
                segm_output[token_idx, head_idx, :, :] = s_out

        # Run Triton kernel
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

        # Run PyTorch reference
        ref_output = _torch_reduce_segments_ref(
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
            head_size_padded=head_size_padded,
        )

        # Compare results
        if dtype == torch.float32:
            atol, rtol = 1e-5, 1e-5
        elif dtype == torch.bfloat16:
            atol, rtol = 1e-2, 1e-2
        else:
            atol, rtol = 1e-3, 1e-3

        torch.testing.assert_close(output, ref_output, atol=atol, rtol=rtol)
