"""
Generalization tests for DecodeAttention Stage1
Tests various seq_len, batch, head configurations with dynamic BLOCK_N
"""

import math
import os
import sys

import pytest
import torch

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append("..")

from kernel.triton_decode_attention import (
    decode_attention_fwd_stage1,
    next_power_of_2,
    select_block_n,
)
from common.test_common import cal_precision, convert_tensor_with_device_type

# ==============================================================================
# Test Configurations: (batch, num_heads, num_kv_heads, seq_len, head_dim, page_size, num_kv_splits, logit_cap)
# ==============================================================================

GENERALIZATION_CASES = [
    # === Short sequences (seq_len <= 128) ===
    (1, 8, 2, 64, 128, 16, 1, 0.0),
    (2, 8, 2, 64, 128, 16, 2, 0.0),
    (2, 8, 2, 128, 128, 16, 2, 0.0),
    (4, 16, 4, 128, 64, 32, 2, 0.0),
    # === Medium sequences (128 < seq_len <= 1024) ===
    (2, 8, 2, 256, 128, 32, 4, 0.0),
    (2, 8, 2, 512, 128, 64, 4, 0.0),
    (4, 16, 4, 512, 128, 64, 4, 0.0),
    (2, 8, 2, 1024, 128, 64, 8, 0.0),
    # === Long sequences (seq_len > 1024) ===
    (2, 8, 2, 2048, 128, 128, 16, 0.0),
    (4, 16, 4, 4096, 128, 128, 16, 0.0),
    # === Edge cases ===
    (1, 1, 1, 1, 128, 1, 1, 0.0),  # Minimum unit
    (1, 8, 1, 128, 128, 128, 1, 0.0),  # MQA
    (2, 8, 8, 128, 128, 16, 2, 0.0),  # MHA (kv_group_num=1)
    # === Non-power-of-2 head_dim ===
    (2, 8, 2, 128, 96, 16, 2, 0.0),
    (2, 8, 2, 128, 144, 16, 2, 0.0),
    # === logit_cap enabled ===
    (2, 8, 2, 128, 128, 16, 2, 30.0),
    (2, 8, 2, 256, 128, 32, 4, 50.0),
    # === Different page sizes ===
    (2, 8, 2, 128, 128, 1, 2, 0.0),  # page_size=1
    (2, 8, 2, 256, 128, 64, 4, 0.0),  # page_size=64
]


# ==============================================================================
# Helper: Reference Implementation for Validation
# ==============================================================================


def ref_decode_attention_stage1(
    q, k, v, req_to_tokens, b_seq_len, sm_scale, page_size, num_kv_splits, logit_cap
):
    """
    PyTorch reference implementation for validation.
    """
    batch, num_heads, head_dim = q.shape
    seq_len = k.shape[0]
    num_kv_heads = k.shape[1]
    kv_group_num = num_heads // num_kv_heads

    output = torch.zeros(
        batch,
        num_heads,
        num_kv_splits,
        head_dim + 1,
        dtype=torch.float32,
        device=q.device,
    )

    for b in range(batch):
        seq_len_b = b_seq_len[b].item()
        kv_len_per_split = math.ceil(seq_len_b / num_kv_splits)

        for h in range(num_heads):
            kv_h = h // kv_group_num
            q_vec = q[b, h].float()  # [head_dim]

            for split in range(num_kv_splits):
                split_start = kv_len_per_split * split
                split_end = min(split_start + kv_len_per_split, seq_len_b)

                if split_start >= split_end:
                    continue

                e_max = float("-inf")
                e_sum = 0.0
                acc = torch.zeros(head_dim, dtype=torch.float32, device=q.device)

                for start_n in range(split_start, split_end, 64):  # BLOCK_N=64 for ref
                    end_n = min(start_n + 64, split_end)
                    offs_n = torch.arange(start_n, end_n, device=q.device)

                    # Page table lookup
                    page_nums = req_to_tokens[b, offs_n // page_size]
                    kv_locs = page_nums * page_size + offs_n % page_size

                    # Load K, V
                    k_block = k[kv_locs, kv_h].float()  # [block_n, head_dim]
                    v_block = v[kv_locs, kv_h].float()  # [block_n, head_dim]

                    # QK
                    qk = (
                        torch.matmul(q_vec.unsqueeze(0), k_block.T).squeeze(0)
                        * sm_scale
                    )

                    # logit_cap
                    if logit_cap > 0:
                        qk = logit_cap * torch.tanh(qk / logit_cap)

                    # Mask
                    mask = offs_n < split_end
                    qk = torch.where(
                        mask, qk, torch.tensor(float("-inf"), device=q.device)
                    )

                    # Softmax update
                    n_e_max = torch.max(qk.max(), torch.tensor(e_max, device=q.device))
                    re_scale = torch.exp(torch.tensor(e_max - n_e_max, device=q.device))
                    p = torch.exp(qk - n_e_max)

                    acc = acc * re_scale + torch.matmul(
                        p.unsqueeze(0), v_block
                    ).squeeze(0)
                    e_sum = e_sum * re_scale + p.sum()
                    e_max = n_e_max.item()

                # Store
                output[b, h, split, :head_dim] = acc / e_sum
                output[b, h, split, head_dim] = e_max + math.log(e_sum)

    return output


# ==============================================================================
# Generalization Tests
# ==============================================================================


class TestDecodeAttentionGeneralization:
    @pytest.mark.generalization
    @pytest.mark.parametrize("config", GENERALIZATION_CASES)
    def test_correctness_and_precision(self, config):
        """
        Test functional correctness and precision against PyTorch reference.
        """
        (
            batch,
            num_heads,
            num_kv_heads,
            seq_len,
            head_dim,
            page_size,
            num_kv_splits,
            logit_cap,
        ) = config

        device = "npu"
        dtype = torch.float16

        # Create tensors
        torch.manual_seed(42)
        q = torch.randn(batch, num_heads, head_dim, dtype=dtype, device=device)
        k_buffer = torch.randn(
            seq_len, num_kv_heads, head_dim, dtype=dtype, device=device
        )
        v_buffer = torch.randn(
            seq_len, num_kv_heads, head_dim, dtype=dtype, device=device
        )
        att_out = torch.zeros(
            batch,
            num_heads,
            num_kv_splits,
            head_dim + 1,
            dtype=torch.float32,
            device=device,
        )

        # Page table
        max_page_num = (seq_len + page_size - 1) // page_size
        req_to_tokens = torch.zeros(
            batch, max_page_num, dtype=torch.int32, device=device
        )
        for b in range(batch):
            for p in range(max_page_num):
                req_to_tokens[b, p] = min(p, max_page_num - 1)

        b_seq_len = torch.full((batch,), seq_len, dtype=torch.int32, device=device)
        sm_scale = 1.0 / math.sqrt(head_dim)

        # Run Triton kernel
        decode_attention_fwd_stage1(
            q=q,
            k_buffer=k_buffer,
            v_buffer=v_buffer,
            att_out=att_out,
            req_to_tokens=req_to_tokens,
            b_seq_len=b_seq_len,
            sm_scale=sm_scale,
            page_size=page_size,
            logit_cap=logit_cap,
            num_kv_splits=num_kv_splits,
            use_1d_grid=True,
        )

        # Run reference
        ref_out = ref_decode_attention_stage1(
            q.cpu(),
            k_buffer.cpu(),
            v_buffer.cpu(),
            req_to_tokens.cpu(),
            b_seq_len.cpu(),
            sm_scale,
            page_size,
            num_kv_splits,
            logit_cap,
        ).to(device)

        # Validate
        assert not torch.isnan(att_out).any(), "Output contains NaN"
        assert not torch.isinf(att_out).any(), "Output contains Inf"

        # Precision check (relaxed for FP16)
        print(
            f"\nConfig: batch={batch}, heads={num_heads}, seq={seq_len}, "
            f"BLOCK_N={select_block_n(seq_len, num_kv_splits, head_dim)}"
        )

        relative_max, relative_mean, rmse = cal_precision(att_out, ref_out)

        # Thresholds for FP16
        assert relative_max < 0.1, f"Max relative error {relative_max} too large"
        assert relative_mean < 0.05, f"Mean relative error {relative_mean} too large"
        assert rmse < 0.1, f"RMSE {rmse} too large"

    @pytest.mark.generalization
    def test_dynamic_block_n(self):
        """Verify BLOCK_N selection logic."""
        test_cases = [
            (64, 1, 128, 64),  # Short seq, single split
            (128, 2, 128, 32),  # Small per-split work
            (256, 4, 128, 32),  # Medium
            (512, 4, 128, 64),  # Medium
            (1024, 8, 128, 64),  # Long
            (4096, 16, 128, 64),  # Very long
        ]

        for seq_len, num_kv_splits, head_dim, expected in test_cases:
            block_n = select_block_n(seq_len, num_kv_splits, head_dim)
            assert block_n & (block_n - 1) == 0, f"BLOCK_N={block_n} not power of 2"
            assert block_n == expected, (
                f"seq={seq_len}, splits={num_kv_splits}: "
                f"expected {expected}, got {block_n}"
            )

    @pytest.mark.generalization
    def test_1d_grid_decomposition(self):
        """Verify 1D grid produces correct results vs 3D grid."""
        batch, num_heads, seq_len = 2, 8, 128
        num_kv_splits = 2
        head_dim = 128
        page_size = 16

        device = "npu"
        torch.manual_seed(42)

        q = torch.randn(batch, num_heads, head_dim, dtype=torch.float16, device=device)
        k_buffer = torch.randn(
            seq_len, num_heads // 2, head_dim, dtype=torch.float16, device=device
        )
        v_buffer = torch.randn(
            seq_len, num_heads // 2, head_dim, dtype=torch.float16, device=device
        )

        # 1D grid output
        out_1d = torch.zeros(
            batch,
            num_heads,
            num_kv_splits,
            head_dim + 1,
            dtype=torch.float32,
            device=device,
        )
        max_page_num = (seq_len + page_size - 1) // page_size
        req_to_tokens = (
            torch.arange(max_page_num, dtype=torch.int32, device=device)
            .unsqueeze(0)
            .repeat(batch, 1)
        )
        b_seq_len = torch.full((batch,), seq_len, dtype=torch.int32, device=device)

        decode_attention_fwd_stage1(
            q,
            k_buffer,
            v_buffer,
            out_1d,
            req_to_tokens,
            b_seq_len,
            1.0 / math.sqrt(head_dim),
            page_size,
            0.0,
            num_kv_splits=num_kv_splits,
            use_1d_grid=True,
        )

        # 3D grid output
        out_3d = torch.zeros_like(out_1d)
        decode_attention_fwd_stage1(
            q,
            k_buffer,
            v_buffer,
            out_3d,
            req_to_tokens,
            b_seq_len,
            1.0 / math.sqrt(head_dim),
            page_size,
            0.0,
            num_kv_splits=num_kv_splits,
            use_1d_grid=False,
        )

        # Should be identical
        diff = torch.abs(out_1d - out_3d).max()
        assert diff < 1e-5, f"1D and 3D grid results differ by {diff}"


if __name__ == "__main__":
    # Run quick self-test
    pytest.main([__file__, "-v", "-m", "generalization"])
