# Copyright © 2026 Huawei Technologies Co., Ltd.

import torch
import pytest

from triton_ascend_kernels.attention.fla import chunk_local_cumsum_fla


def pytorch_chunk_local_cumsum(
    g: torch.Tensor,
    chunk_size: int,
    reverse: bool = False,
    scale: float = None,
) -> torch.Tensor:
    """Local cumsum within each chunk along sequence dim. g: [B, T, H]."""
    B, T, H = g.shape
    out = torch.empty(B, T, H, device=g.device, dtype=torch.float32)
    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        chunk = g[:, start:end, :].to(torch.float32)
        if reverse:
            cs = chunk.cumsum(dim=1)
            total = chunk.sum(dim=1, keepdim=True)
            cs = -cs + total + chunk
        else:
            cs = chunk.cumsum(dim=1)
        if scale is not None:
            cs = cs * scale
        out[:, start:end, :] = cs
    return out


@pytest.mark.parametrize(
    "batch, seq_len, head_num, chunk_size, reverse, scale, dtype",
    [
        (batch, seq_len, head_num, chunk_size, reverse, scale, dtype)
        for batch, seq_len in [
            [1, 64],
            [1, 128],
            [1, 256],
            [2, 64],
            [2, 128],
            [4, 64],
        ]
        for head_num in [4, 8]
        for chunk_size in [64]
        for reverse in [False, True]
        for scale in [None, 0.5]
        for dtype in [torch.float16, torch.bfloat16]
    ],
)
def test_chunk_local_cumsum_fla(
    batch, seq_len, head_num, chunk_size, reverse, scale, dtype
):
    device = "npu"
    torch.manual_seed(42)
    g = torch.randn(batch, seq_len, head_num, device=device, dtype=dtype)

    triton_out = chunk_local_cumsum_fla(
        g=g.clone(),
        chunk_size=chunk_size,
        reverse=reverse,
        scale=scale,
        head_first=False,
        output_dtype=torch.float32,
    )
    pytorch_out = pytorch_chunk_local_cumsum(
        g=g, chunk_size=chunk_size, reverse=reverse, scale=scale
    )

    torch.testing.assert_close(triton_out, pytorch_out, atol=0.01, rtol=0.01)
