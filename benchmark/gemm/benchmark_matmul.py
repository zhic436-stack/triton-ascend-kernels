import torch
import pytest
import triton

from triton_ascend_kernels.gemm import matmul


MATMUL_SHAPES_MKN = [(2048, 7168, 16384)]


@pytest.mark.matmul
@pytest.mark.parametrize("M, K, N", MATMUL_SHAPES_MKN)
@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_benchmark_matmul(M, K, N, dtype):
    mat_a = torch.randn([M, K], dtype=dtype, device="npu")
    mat_b = torch.randn([K, N], dtype=dtype, device="npu")

    # Quantiles for timing measurement
    quantiles = [0.5, 0.2, 0.8]

    # Benchmark PyTorch implementation
    torch_ms, torch_min_ms, torch_max_ms = triton.testing.do_bench(
        lambda: torch.matmul(mat_a, mat_b),
        quantiles=quantiles,
    )

    # Benchmark Triton implementation
    triton_ms, triton_min_ms, triton_max_ms = triton.testing.do_bench(
        lambda: matmul(mat_a, mat_b),
        quantiles=quantiles,
    )

    # Calculate speedup
    speedup = torch_ms / triton_ms

    # Print results
    print(f"\n{'='*80}")
    print(f"MatMul Benchmark: M={M}, N={N}, K={K}, dtype={dtype}")
    print(f"{'='*80}")
    print(
        f"PyTorch:  {torch_ms:.4f} ms (min: {torch_min_ms:.4f}, max: {torch_max_ms:.4f})"
    )
    print(
        f"Triton:   {triton_ms:.4f} ms (min: {triton_min_ms:.4f}, max: {triton_max_ms:.4f})"
    )
    print(f"Speedup:  {speedup:.2f}x")
    print(f"{'='*80}\n")

    # Assert that Triton implementation is not significantly slower
    # Allow for some variance, but ensure it's at least 60% of PyTorch speed
    assert (
        speedup >= 0.6
    ), f"Triton implementation is significantly slower: {triton_ms:.4f} ms vs PyTorch {torch_ms:.4f} ms"
