from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from triton_ascend_kernels.attention.kda_gate_fwd import (
    fused_kda_gate,
    launch_kda_gate_fwd,
)


def _require_npu() -> None:
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("NPU runtime is unavailable")


def _validate_close(reference: torch.Tensor, actual: torch.Tensor) -> None:
    torch.testing.assert_close(reference, actual, rtol=1e-5, atol=1e-5, equal_nan=True)


def _reference_kda_gate(
    g: torch.Tensor,
    A: torch.Tensor,
    head_k_dim: int,
    g_bias: torch.Tensor | None = None,
    beta: float = 1.0,
    threshold: float = 20.0,
    return_flat: bool = False,
) -> torch.Tensor:
    orig_shape = g.shape[:-1]
    flat_g = g.reshape(-1, g.shape[-1]).to(torch.float32)
    num_heads = A.numel()

    x = flat_g.view(-1, num_heads, head_k_dim)
    if g_bias is not None:
        x = x + g_bias.reshape(num_heads, head_k_dim).to(torch.float32).unsqueeze(0)

    scale = -torch.exp(A.reshape(num_heads).to(torch.float32)).view(1, num_heads, 1)
    y = scale * F.softplus(x, beta=beta, threshold=threshold)
    if return_flat:
        return y.view(-1, num_heads * head_k_dim)
    return y.view(*orig_shape, num_heads, head_k_dim)


def _make_inputs(
    *,
    batch_size: int = 2,
    seq_len: int = 16,
    num_heads: int = 8,
    head_k_dim: int = 16,
    dtype: torch.dtype = torch.float32,
    device: str = "npu",
    has_bias: bool = True,
):
    torch.manual_seed(0)
    g = torch.randn(
        batch_size, seq_len, num_heads * head_k_dim, dtype=dtype, device=device
    )
    A = torch.randn(num_heads, dtype=torch.float32, device=device)
    g_bias = (
        torch.randn(num_heads * head_k_dim, dtype=torch.float32, device=device)
        if has_bias
        else None
    )
    return g, A, g_bias


def test_fused_kda_gate_rejects_hidden_size_mismatch() -> None:
    g = torch.randn(2, 15, 33, dtype=torch.float32)
    A = torch.randn(2, dtype=torch.float32)

    with pytest.raises(ValueError, match="expected hidden_size"):
        fused_kda_gate(g, A, head_k_dim=16)


@pytest.mark.functiontest
@pytest.mark.parametrize("has_bias", [False, True])
def test_accuracy_fused_kda_gate(has_bias: bool) -> None:
    _require_npu()

    g, A, g_bias = _make_inputs(has_bias=has_bias)
    reference = _reference_kda_gate(g, A, head_k_dim=16, g_bias=g_bias)
    actual = fused_kda_gate(g, A, head_k_dim=16, g_bias=g_bias)

    _validate_close(reference, actual)


@pytest.mark.functiontest
def test_accuracy_fused_kda_gate_bfloat16_input() -> None:
    _require_npu()

    g, A, g_bias = _make_inputs(dtype=torch.bfloat16, has_bias=True)
    reference = _reference_kda_gate(
        g,
        A,
        head_k_dim=16,
        g_bias=g_bias,
        beta=1.0,
        threshold=20.0,
    )
    actual = fused_kda_gate(
        g,
        A,
        head_k_dim=16,
        g_bias=g_bias,
        beta=1.0,
        threshold=20.0,
    )

    torch.testing.assert_close(
        reference.to(torch.float32),
        actual.to(torch.float32),
        rtol=5e-3,
        atol=5e-3,
        equal_nan=True,
    )


@pytest.mark.functiontest
def test_accuracy_launch_kda_gate_fwd_with_padded_rows() -> None:
    _require_npu()

    num_rows = 64
    valid_tokens = 32
    num_heads = 8
    head_k_dim = 16
    hidden_size = num_heads * head_k_dim

    torch.manual_seed(0)
    g = torch.randn(num_rows, hidden_size, dtype=torch.float32, device="npu")
    A = torch.randn(num_heads, dtype=torch.float32, device="npu")
    g_bias = torch.randn(hidden_size, dtype=torch.float32, device="npu")
    y = torch.zeros(num_rows, hidden_size, dtype=torch.float32, device="npu")

    reference = _reference_kda_gate(
        g[:valid_tokens],
        A,
        head_k_dim=head_k_dim,
        g_bias=g_bias,
        return_flat=True,
    )

    launch_kda_gate_fwd(
        g,
        A,
        y,
        g_bias=g_bias,
        T=valid_tokens,
        H=num_heads,
        D=head_k_dim,
        BT=16,
        BD=16,
        grid=(2, num_heads),
    )

    _validate_close(reference, y[:valid_tokens])
    torch.testing.assert_close(
        y[valid_tokens:],
        torch.zeros_like(y[valid_tokens:]),
        rtol=0.0,
        atol=0.0,
    )
