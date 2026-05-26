import torch
import triton
import torch_npu
from kernel.matmul import matmul


def test_matmul(test_cases):
    """基础功能测试"""
    print("\n" + "=" * 60)
    print("基础功能测试")
    print("=" * 60)

    torch.manual_seed(42)

    for M, K, N in test_cases:
        # 生成随机数据
        a = torch.randn(M, K, device='npu', dtype=torch.float16)
        b = torch.randn(K, N, device='npu', dtype=torch.float16)

        # Triton实现
        c_triton = matmul(a, b)

        # PyTorch参考
        c_torch = torch.matmul(a, b)

        # 验证结果
        max_diff = torch.max(torch.abs(c_triton - c_torch)).item()
        mean_diff = torch.mean(torch.abs(c_triton - c_torch)).item()

        status = "✓" if max_diff < 1.0 else "✗"
        print(f"M={M:4d} K={K:4d} N={N:4d} | max_diff={max_diff:.6f} mean={mean_diff:.6f} {status}")


def benchmark(a, b, provider="triton"):
    if provider == "triton":
        def fn():
            return matmul(a, b)
    elif provider == "torch":
        def fn():
            return torch.matmul(a, b)
    else:
        raise ValueError(f"Unknown provider: {provider}")
    # 预热
    for _ in range(10):
        try:
            # 忽略返回值，仅用于触发执行预热
            _ = fn()
        except Exception as e:
            raise RuntimeError(f"Preheating call failed: {e}") from e
    # 测时
    ms = triton.testing.do_bench(fn, rep=100, quantiles=None)
    return ms


def do_benchmark(M, K, N):
    print(f"性能基准测试: M={M}, K={K}, N={N}")
    # 生成数据
    a = torch.randn(M, K, device='npu', dtype=torch.float16)
    b = torch.randn(K, N, device='npu', dtype=torch.float16)

    # 计算TFLOPS
    flops = 2 * M * N * K  # 每次乘加2个FLOP

    triton_time = benchmark(a, b, "triton")
    triton_tflops = flops / (triton_time / 1000) / 1e12
    torch_time = benchmark(a, b, "torch")
    torch_tflops = flops / (torch_time / 1000) / 1e12

    print(f"  Triton: {triton_time:.3f} ms, {triton_tflops:.3f} TFLOPS")
    print(f"  PyTorch: {torch_time:.3f} ms, {torch_tflops:.3f} TFLOPS")
    print(f"  加速比: {torch_time / triton_time:.3f}x")


def batch_do_benchmark(test_cases):
    """性能基准测试"""
    print("\n" + "=" * 60)
    print("性能基准测试")
    print("=" * 60)

    for M, K, N in test_cases:
        do_benchmark(M, K, N)


if __name__ == "__main__":
    # 测试不同尺寸
    test_cases1 = [
        (32, 32, 32),
        (64, 64, 64),
        (128, 128, 128),
        (256, 256, 256),
        (512, 512, 512),
        (1024, 1024, 1024),
        (2048, 2048, 2048),
        (4096, 4096, 4096),
        (8192, 8192, 8192),
    ]

    test_cases2 = [
        (33, 31, 33),
        (60, 70, 80),
        (120, 130, 120),
        (300, 257, 250),
        (513, 513, 513),
        (1000, 1030, 1020),
        (2050, 2040, 2050),
        (4000, 4100, 4100),
    ]

    # 运行测试
    test_matmul(test_cases1)
    batch_do_benchmark(test_cases1)

    print("\n" + "=" * 60)
    print("所有测试完成!")
    print("=" * 60)
