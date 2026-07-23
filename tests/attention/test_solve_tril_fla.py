# Copyright © 2026 Huawei Technologies Co., Ltd.

import pytest
import torch
import torch.nn.functional as F

from triton_ascend_kernels.attention.fla import solve_tril_fla
from triton_ascend_kernels.attention.fla.utils import prepare_chunk_indices

device = "npu"

_DENSE_CASES = [
    (1, 64, 4, 16, torch.bfloat16),
    (1, 128, 4, 32, torch.bfloat16),
    (1, 128, 4, 64, torch.bfloat16),
    (2, 256, 2, 64, torch.bfloat16),
    (1, 256, 4, 128, torch.bfloat16),
    (1, 64, 4, 16, torch.float16),
    (1, 128, 4, 64, torch.float16),
    (1, 256, 4, 128, torch.float16),
]
_DENSE_IDS = ["B{}-T{}-H{}-BT{}-{}".format(*c) for c in _DENSE_CASES]

_VARLEN_CASES = [
    ([64], 4, 16, torch.bfloat16),
    ([128], 4, 32, torch.bfloat16),
    ([128], 4, 64, torch.bfloat16),
    ([256], 4, 128, torch.bfloat16),
    ([32, 64, 16], 4, 32, torch.bfloat16),
    ([64, 128, 64], 4, 64, torch.bfloat16),
    ([128, 128], 4, 128, torch.float16),
]
_VARLEN_IDS = ["seqlens{}-H{}-BT{}-{}".format(*c) for c in _VARLEN_CASES]


def _build_one_batch(T, H, BT, dtype):
    """Build [1, T, H, BT] where each consecutive BT rows form a strictly
    lower-triangular BT x BT block (per head).
    """
    k = F.normalize(
        torch.randn((1, H, T, BT), dtype=torch.float32, device=device), dim=-1
    )
    padding_size = (BT - T % BT) % BT
    k_padded = F.pad(k, (0, 0, 0, padding_size, 0, 0, 0, 0))
    k_padded = k_padded.reshape(1, H, -1, BT, BT)
    A_part = (k_padded @ k_padded.transpose(-1, -2)).tril(-1)
    A_part = A_part.reshape(1, H, -1, BT)[:, :, :T, :].transpose(1, 2).contiguous()
    return A_part.to(dtype)


def _build_strictly_lower_triangular(B, T, H, BT, dtype):
    """Build [B, T, H, BT]. T may be a list of segment lengths for varlen
    (returns B=1 with cu_seqlens).
    """
    if isinstance(T, (list, tuple)):
        seqlens = list(T)
        cu_seqlens = torch.tensor(
            [0] + list(torch.cumsum(torch.tensor(seqlens), dim=0).tolist()),
            dtype=torch.long,
            device=device,
        )
        A_list = [_build_one_batch(seg, H, BT, dtype) for seg in seqlens]
        A = torch.cat(A_list, dim=1).contiguous()
        return A, cu_seqlens

    A = torch.cat(
        [_build_one_batch(T, H, BT, dtype) for _ in range(B)], dim=0
    ).contiguous()
    return A, None


def _ref_solve_tril(A, cu_seqlens, BT):
    """Reference (I + A)^-1 chunk-wise in fp32 with torch.inverse.

    A: [B, T, H, BT]
    Returns: [B, T, H, BT]

    For dense (cu_seqlens is None) iterate over batch; for varlen iterate over
    segments within batch 0 (the standard cu_seqlens convention).
    """
    B, T, H, _ = A.shape
    A = A.to(torch.float32)
    out = torch.empty_like(A, dtype=torch.float32)
    eye = torch.eye(BT, device=A.device, dtype=torch.float32)

    if cu_seqlens is None:
        seg_list = [(b, 0, T) for b in range(B)]
    else:
        seg_list = [
            (0, int(cu_seqlens[s].item()), int(cu_seqlens[s + 1].item()))
            for s in range(len(cu_seqlens) - 1)
        ]

    for b, bos, eos in seg_list:
        seg = eos - bos
        n_blocks = (seg + BT - 1) // BT
        for j in range(n_blocks):
            r0 = j * BT
            r1 = min(r0 + BT, seg)
            start = bos + r0
            end = bos + r1
            n = r1 - r0
            block = A[b, start:end]
            for h in range(H):
                bl = block[:, h, :]
                padded = torch.zeros(BT, BT, device=A.device, dtype=torch.float32)
                padded[:n, :] = bl
                inv = torch.inverse(padded + eye)
                out[b, start:end, h, :] = inv[:n, :].to(out.dtype)
    return out


@pytest.mark.parametrize(
    ("B", "T", "H", "BT", "dtype"),
    _DENSE_CASES,
    ids=_DENSE_IDS,
)
def test_solve_tril_fla_dense(B: int, T: int, H: int, BT: int, dtype: torch.dtype):
    torch.manual_seed(42)
    A, _ = _build_strictly_lower_triangular(B, T, H, BT, dtype)
    tri = solve_tril_fla(A, cu_seqlens=None, output_dtype=torch.float32)
    ref = _ref_solve_tril(A, None, BT).to(torch.float32)
    torch.testing.assert_close(tri, ref, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize(
    ("seqlens", "H", "BT", "dtype"),
    _VARLEN_CASES,
    ids=_VARLEN_IDS,
)
def test_solve_tril_fla_varlen(seqlens: list, H: int, BT: int, dtype: torch.dtype):
    torch.manual_seed(42)
    B = 1
    A, cu_seqlens = _build_strictly_lower_triangular(B, seqlens, H, BT, dtype)

    LARGE_BLOCK_T = 608 * 2
    chunk_indices_out = {
        str(LARGE_BLOCK_T): prepare_chunk_indices(cu_seqlens, LARGE_BLOCK_T),
        str(32): prepare_chunk_indices(cu_seqlens, 32),
        str(64): prepare_chunk_indices(cu_seqlens, 64),
        str(BT): prepare_chunk_indices(cu_seqlens, BT),
    }

    tri = solve_tril_fla(
        A,
        cu_seqlens=cu_seqlens,
        chunk_indices_out=chunk_indices_out,
        output_dtype=torch.float32,
    )
    ref = _ref_solve_tril(A, cu_seqlens, BT).to(torch.float32)
    torch.testing.assert_close(tri, ref, atol=1e-3, rtol=1e-3)
