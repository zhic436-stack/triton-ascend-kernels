import sys
import time
from pathlib import Path
import numpy as np

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from kernel.softmaxV2 import softmaxV2

cpu_type = "npu"
# =========================
# 工具函数
# =========================


def sync_device(x):
    if x.device.type == "cuda":
        torch.cuda.synchronize()
    elif hasattr(torch, x.device.type):
        backend = getattr(torch, x.device.type)
        if hasattr(backend, "synchronize"):
            backend.synchronize()


def compute_error(y, ref):
    diff = (y - ref).abs()
    max_abs = diff.max().item()
    mean_abs = diff.mean().item()

    rel = diff / (ref.abs() + 1e-8)
    max_rel = rel.max().item()
    mean_rel = rel.mean().item()

    return {
        "max_abs": max_abs,
        "mean_abs": mean_abs,
        "max_rel": max_rel,
        "mean_rel": mean_rel,
    }


# =========================
# 精度测试
# =========================


def test_accuracy():
    print("\n===== Accuracy Test =====")

    shapes = [
        (1, 16),
        (32, 32),
        (128, 128),
        (512, 512),
        (1024, 1024),
        (64, 4096),
        (32, 8192),
        (16, 16384),
        (2, 3, 4, 5),
        (4, 8, 1024),
        # coreDim > 65535 测试用例
        (70000, 128),
        (100000, 64),
        (131072, 32),
    ]

    dtypes = [torch.float32, torch.float16, torch.bfloat16]

    for dtype in dtypes:
        print(f"\n--- dtype: {dtype} ---")

        for shape in shapes:
            for dim in range(len(shape)):
                x = torch.randn(*shape, device=cpu_type, dtype=dtype)

                y = softmaxV2(x, dim=dim)
                ref = torch.softmax(x, dim=dim)

                err = compute_error(y.float(), ref.float())

                print(
                    f"shape={shape}, dim={dim} -> "
                    f"max_abs={err['max_abs']:.3e}, "
                    f"max_rel={err['max_rel']:.3e}"
                )


# =========================
# 数值稳定性测试（重点）
# =========================


def test_numerical_stability():
    print("\n===== Numerical Stability Test =====")

    test_inputs = [
        torch.full((32, 128), 10000.0),  # 大正数
        torch.full((32, 128), -10000.0),  # 大负数
        torch.randn(32, 128) * 100,  # 高方差
        torch.linspace(-1000, 1000, 1024).view(1, -1),
    ]

    for i, x in enumerate(test_inputs):
        x = x.to(device=cpu_type, dtype=torch.float32)

        y = softmaxV2(x)
        ref = torch.softmax(x, dim=-1)

        err = compute_error(y, ref)

        print(
            f"case {i}: max_abs={err['max_abs']:.3e}, " f"max_rel={err['max_rel']:.3e}"
        )


# =========================
# 性能测试
# =========================


def benchmark_one(shape, dtype=torch.float16, iters=100):
    x = torch.randn(*shape, device=cpu_type, dtype=dtype)

    # warmup
    for _ in range(10):
        softmaxV2(x)
        torch.softmax(x, dim=-1)

    sync_device(x)

    # Triton
    times = []
    for _ in range(iters):
        start = time.time()
        softmaxV2(x)
        sync_device(x)
        times.append(time.time() - start)

    triton_times = np.array(times)

    # Torch
    times = []
    for _ in range(iters):
        start = time.time()
        torch.softmax(x, dim=-1)
        sync_device(x)
        times.append(time.time() - start)

    torch_times = np.array(times)

    def stats(arr):
        return {
            "mean": arr.mean(),
            "p50": np.percentile(arr, 50),
            "p90": np.percentile(arr, 90),
        }

    t_stats = stats(triton_times)
    p_stats = stats(torch_times)

    # 吞吐（GB/s）
    test_bytes = x.numel() * x.element_size()
    gb = test_bytes / 1e9

    t_bw = gb / t_stats["mean"]
    p_bw = gb / p_stats["mean"]

    print(f"\nShape: {shape}, dtype={dtype}")
    print(
        f"Triton: mean={t_stats['mean']:.6f}s, "
        f"P50={t_stats['p50']:.6f}s, "
        f"P90={t_stats['p90']:.6f}s, "
        f"BW={t_bw:.2f} GB/s"
    )

    print(
        f"Torch : mean={p_stats['mean']:.6f}s, "
        f"P50={p_stats['p50']:.6f}s, "
        f"P90={p_stats['p90']:.6f}s, "
        f"BW={p_bw:.2f} GB/s"
    )

    print(f"Speedup: {p_stats['mean'] / t_stats['mean']:.2f}x")


def test_performance():
    print("\n===== Performance Test =====")

    shapes = [
        (1024, 128),
        (1024, 512),
        (1024, 1024),
        (512, 4096),
        (256, 8192),
        (128, 16384),
    ]

    for shape in shapes:
        benchmark_one(shape, dtype=torch.float16)


# =========================
# 端到端验证
# =========================


def test_end_to_end():
    print("\n===== End-to-End Check =====")

    x = torch.randn(4, 8, 1024, device=cpu_type, dtype=torch.float32)

    y = softmaxV2(x, dim=-1)
    ref = torch.softmax(x, dim=-1)

    torch.testing.assert_close(y.cpu(), ref.cpu(), rtol=1e-4, atol=1e-5)

    print("End-to-end test PASSED")


# =========================
# 主入口
# =========================


def main():
    test_accuracy()
    test_numerical_stability()
    test_performance()
    test_end_to_end()


if __name__ == "__main__":
    main()
