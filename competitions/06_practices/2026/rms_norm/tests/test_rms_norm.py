import sys
import itertools
from typing import List, Tuple
from pathlib import Path

import torch
import triton

sys.path.append(str(Path(__file__).parents[1]))
sys.path.append(str(Path(__file__).parents[2]))
from kernel.rms_norm import rms_norm
from utils.utils import get_device

DEVICE = get_device()


# ========== 精度测试工具 ==========
def rms_norm_torch(x, weight, eps=1e-5):
    """手动实现 RMSNorm，作为基准之一（支持多维）"""
    x_mean = torch.mean(x * x, dim=-1, keepdim=True)
    x_rsqrt = torch.rsqrt(x_mean + eps)
    y = x * x_rsqrt * weight
    return y, x_rsqrt.squeeze(-1)


def compute_error(y_pred, y_true):
    """返回最大绝对误差、平均绝对误差、最大相对误差（忽略小于1e-6的值）"""
    abs_err = torch.abs(y_pred - y_true)
    max_abs_err = torch.max(abs_err).item()
    mean_abs_err = torch.mean(abs_err).item()
    norm = torch.abs(y_true) + 1e-6
    rel_err = abs_err / norm
    max_rel_err = torch.max(rel_err).item()
    return {
        "max_abs_err": max_abs_err,
        "mean_abs_err": mean_abs_err,
        "max_rel_err": max_rel_err,
    }


def test_precision_2d(
    configs: List[Tuple], eps=1e-5, atol_float16=1e-3, atol_float32=1e-5
):
    """
    测试 2D 输入 (M, N) 的精度
    """
    results = []
    for M, N, dtype, weight_mode, x_mode in configs:
        # 跳过超过64KB的配置
        if N * torch.finfo(dtype).bits // 8 > 65536:
            print(f"Skip {M}x{N} {dtype}: feature dim too large (>64KB)")
            continue

        # 生成 weight
        if weight_mode == "ones":
            weight = torch.ones(N, dtype=dtype, device=DEVICE)
        elif weight_mode == "random":
            weight = torch.rand(N, dtype=dtype, device=DEVICE) * 2 - 1
        else:
            raise ValueError(f"Unknown weight_mode: {weight_mode}")

        # 生成 x (2D)
        if x_mode == "random":
            x = torch.randn(M, N, dtype=dtype, device=DEVICE) * 0.5 - 2.3
        elif x_mode == "zeros":
            x = torch.zeros(M, N, dtype=dtype, device=DEVICE)
        elif x_mode == "ones":
            x = torch.ones(M, N, dtype=dtype, device=DEVICE)
        elif x_mode == "large":
            x = torch.full((M, N), 1e4, dtype=dtype, device=DEVICE)
        else:
            raise ValueError(f"Unknown x_mode: {x_mode}")

        # Triton 前向
        y_triton, _ = rms_norm(x, weight, eps)
        torch.npu.synchronize()

        # PyTorch 官方（如果可用）或手动实现
        try:
            y_torch = torch.nn.functional.rms_norm(x, (N,), weight, eps)
            using_native = True
        except AttributeError:
            y_torch, _ = rms_norm_torch(x, weight, eps)
            using_native = False

        err = compute_error(y_triton, y_torch)
        atol = atol_float16 if dtype == torch.float16 else atol_float32
        passed = err["max_abs_err"] < atol

        results.append(
            {
                "M": M,
                "N": N,
                "dtype": dtype,
                "weight": weight_mode,
                "x": x_mode,
                "using_native": using_native,
                "max_abs_err": err["max_abs_err"],
                "mean_abs_err": err["mean_abs_err"],
                "max_rel_err": err["max_rel_err"],
                "passed": passed,
            }
        )
        status = "✓" if passed else "✗"
        print(
            f"{status} {dtype} M={M:<5} N={N:<5} weight={weight_mode:<7} x={x_mode:<7} "
            f"max_abs_err={err['max_abs_err']:.3e} (atol={atol})"
        )
    return results


def test_multidim_inputs():
    """测试 1D 和 3D 输入，确保形状正确且精度达标"""
    print("\n========== Multi-dimensional Input Test ==========")
    eps = 1e-5
    # 1D 输入
    x_1d = torch.randn(128, dtype=torch.float32, device=DEVICE)
    weight_1d = torch.randn(128, dtype=torch.float32, device=DEVICE)
    y_triton, _ = rms_norm(x_1d, weight_1d, eps)
    y_torch, _ = rms_norm_torch(x_1d, weight_1d, eps)
    err = compute_error(y_triton, y_torch)
    passed = err["max_abs_err"] < 1e-5
    print(f"1D (128): {'✓' if passed else '✗'} max_abs_err={err['max_abs_err']:.3e}")

    # 3D 输入 [B, T, N]
    B, T, N = 4, 16, 64
    x_3d = torch.randn(B, T, N, dtype=torch.float32, device=DEVICE)
    weight_3d = torch.randn(N, dtype=torch.float32, device=DEVICE)
    y_triton, _ = rms_norm(x_3d, weight_3d, eps)
    y_torch, _ = rms_norm_torch(x_3d, weight_3d, eps)
    err = compute_error(y_triton, y_torch)
    passed = err["max_abs_err"] < 1e-5
    print(
        f"3D ({B},{T},{N}): {'✓' if passed else '✗'} max_abs_err={err['max_abs_err']:.3e}"
    )

    # 检查输出形状
    assert y_triton.shape == (B, T, N), f"Shape mismatch: {y_triton.shape} vs (B,T,N)"
    print("Shape verification passed for 3D input.")


def benchmark(M, N, dtype, provider="triton", eps=1e-5):
    """测前向延迟，返回平均 ms 和 GB/s (输入为2D)"""
    weight = torch.rand(N, dtype=dtype, device=DEVICE)
    x = torch.randn(M, N, dtype=dtype, device=DEVICE) * 0.5 - 2.3

    if provider == "triton":

        def fn():
            return rms_norm(x, weight, eps)[0]

    elif provider == "torch":

        def fn():
            return torch.nn.functional.rms_norm(x, (N,), weight, eps)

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
    # 带宽：读x + 读weight + 写y ≈ 2*M*N*elem
    bytes_per_iter = 2 * M * N * x.element_size()
    gbps = bytes_per_iter / 1e9 / (ms / 1000)
    return ms, gbps


def run_benchmarks():
    """对多种2D配置进行性能测试并打印结果"""
    configs = [
        (128, 768, torch.float32),
        (128, 768, torch.float16),
        (1024, 768, torch.float32),
        (1024, 768, torch.float16),
        (4096, 1024, torch.float32),
        (4096, 1024, torch.float16),
        (1024, 4096, torch.float32),
        (1024, 4096, torch.float16),
        (1024, 8192, torch.float16),  # float32 会超 64KB
    ]
    print("\n========== Performance Benchmark ==========")
    print(
        f"{'M':<6} {'N':<6} {'dtype':<8} {'Triton(ms)':<12} {'Torch(ms)':<12} {'Triton GB/s':<12} {'Torch GB/s':<12}"
    )
    for M, N, dtype in configs:
        # 跳过超限配置
        if N * torch.finfo(dtype).bits // 8 > 65536:
            continue
        ms_triton, gbps_triton = benchmark(M, N, dtype, "triton")
        ms_torch, gbps_torch = benchmark(M, N, dtype, "torch")
        print(
            f"{M:<6} {N:<6} {str(dtype).split('.')[-1]:<8} "
            f"{ms_triton:<12.3f} {ms_torch:<12.3f} "
            f"{gbps_triton:<12.2f} {gbps_torch:<12.2f}"
        )


def single_test(
    M,
    N,
    weight_mode,
    x_mode,
    dtype=torch.float32,
    eps=1e-5,
    atol_float16=1e-3,
    atol_float32=1e-5,
):
    # 生成 weight
    if weight_mode == "ones":
        weight = torch.ones(N, dtype=dtype, device=DEVICE)
    elif weight_mode == "random":
        weight = torch.rand(N, dtype=dtype, device=DEVICE) * 2 - 1
    else:
        raise ValueError(f"Unknown weight_mode: {weight_mode}")

    # 生成 x (2D)
    if x_mode == "random":
        x = torch.randn(M, N, dtype=dtype, device=DEVICE) * 0.5 - 2.3
    elif x_mode == "zeros":
        x = torch.zeros(M, N, dtype=dtype, device=DEVICE)
    elif x_mode == "ones":
        x = torch.ones(M, N, dtype=dtype, device=DEVICE)
    elif x_mode == "large":
        x = torch.full((M, N), 1e4, dtype=dtype, device=DEVICE)
    else:
        raise ValueError(f"Unknown x_mode: {x_mode}")
    pass

    y_triton, _ = rms_norm(x, weight, eps)
    torch.npu.synchronize()

    try:
        y_torch = torch.nn.functional.rms_norm(x, (N,), weight, eps)
        using_native = True
    except AttributeError:
        y_torch, _ = rms_norm_torch(x, weight, eps)
        using_native = False

    torch.npu.synchronize()

    print("before compute_error")
    err = compute_error(y_triton, y_torch)
    print("after compute_error")

    atol = atol_float16 if dtype == torch.float16 else atol_float32
    passed = err["max_abs_err"] < atol

    status = "✓" if passed else "✗"
    print(
        f"{status} {dtype} M={M:<5} N={N:<5} weight={weight_mode:<7} x={x_mode:<7} "
        f"max_abs_err={err['max_abs_err']:.3e} (atol={atol})"
    )


if __name__ == "__main__":
    # 1. 定义 2D 测试配置（M, N, dtype, weight_mode, x_mode）
    Ms = [1, 16, 128, 1024]
    Ns = [128, 256, 512, 1024, 2048, 4096, 8192]

    dtypes = [torch.float32, torch.float16]
    weight_modes = ["ones", "random"]
    x_modes = ["random", "zeros", "ones", "large"]

    configs = list(itertools.product(Ms, Ns, dtypes, weight_modes, x_modes))
    print(
        f"Total 2D precision test cases: {len(configs)} (some may be skipped due to 64KB limit)"
    )

    # 2. 运行 2D 精度测试
    results = test_precision_2d(configs, eps=1e-5)

    # 3. 打印失败案例
    failed = [r for r in results if not r["passed"]]
    if failed:
        print("\n========== Failed Cases (2D) ==========")
        for f in failed:
            print(f)
    else:
        print("\nAll 2D precision tests passed!")

    # 4. 测试多维输入（1D, 3D）
    test_multidim_inputs()

    # 5. 运行性能测试
    run_benchmarks()
