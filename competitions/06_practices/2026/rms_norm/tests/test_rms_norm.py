import sys
import math
import argparse
import itertools
from typing import List, Tuple
from pathlib import Path

import torch
import triton

sys.path.append(str(Path(__file__).parents[1]))
sys.path.append(str(Path(__file__).parents[2]))
from kernel.rms_norm import rms_norm
from kernel.rms_norm_optim import rms_norm_optim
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


def run_kernel(x, weight, eps, mode):
    """根据 mode 调用对应的 kernel，统一返回 y 张量"""
    if mode == "triton":
        y, _ = rms_norm(x, weight, eps)
    elif mode == "triton-optim":
        y = rms_norm_optim(x, weight, eps)
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return y


def test_precision_2d(
    configs: List[Tuple],
    mode="triton",
    eps=1e-5,
    atol_float16=1e-3,
    atol_float32=1e-5,
    device_synchronize=None,
):
    """
    测试 2D 输入 (M, N) 的精度

    Args:
        configs: [(M, N, dtype, weight_mode, x_mode), ...]
        mode: "triton" 或 "triton-optim"
        eps: RMSNorm epsilon
        atol_float16: float16 下的绝对误差容限
        atol_float32: float32 下的绝对误差容限
        device_synchronize: 设备同步函数
    """
    results = []
    for M, N, dtype, weight_mode, x_mode in configs:
        # 原始 triton 模式：跳过 feature dim 超过 64KB 的配置
        if mode == "triton" and N * torch.finfo(dtype).bits // 8 > 65536:
            print(f"Skip {M}x{N} {dtype}: feature dim too large (>64KB)")
            continue

        # 原始 triton 模式：NPU 上 grid > 65536 不支持
        if mode == "triton" and DEVICE == "npu" and M >= 65536:
            print(f"Skip {M}x{N} {dtype}: grid size too large (>65536)")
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

        print(f"Testing: mode={mode} x.shape={x.shape} dtype={dtype}")

        # 调用 Triton kernel
        y_triton = run_kernel(x, weight, eps, mode)
        if device_synchronize is not None:
            device_synchronize()

        # PyTorch 基准
        try:
            y_torch = torch.nn.functional.rms_norm(x, (N,), weight, eps)
            using_native = True
        except (AttributeError, TypeError):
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
                "mode": mode,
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


def test_multidim_inputs(mode="triton"):
    """测试 1D 和 3D 输入，确保形状正确且精度达标"""
    print("\n========== Multi-dimensional Input Test ==========")
    eps = 1e-5

    # 1D 输入
    x_1d = torch.randn(128, dtype=torch.float32, device=DEVICE)
    weight_1d = torch.randn(128, dtype=torch.float32, device=DEVICE)
    y_triton = run_kernel(x_1d, weight_1d, eps, mode)
    y_torch, _ = rms_norm_torch(x_1d, weight_1d, eps)
    err = compute_error(y_triton, y_torch)
    passed = err["max_abs_err"] < 1e-5
    print(f"1D (128): {'✓' if passed else '✗'} max_abs_err={err['max_abs_err']:.3e}")

    # 3D 输入 [B, T, N]
    B, T, N = 4, 16, 64
    x_3d = torch.randn(B, T, N, dtype=torch.float32, device=DEVICE)
    weight_3d = torch.randn(N, dtype=torch.float32, device=DEVICE)

    y_triton = run_kernel(x_3d, weight_3d, eps, mode)
    y_torch, _ = rms_norm_torch(x_3d, weight_3d, eps)
    err = compute_error(y_triton, y_torch)
    passed = err["max_abs_err"] < 1e-5
    print(
        f"3D ({B},{T},{N}): {'✓' if passed else '✗'} max_abs_err={err['max_abs_err']:.3e}"
    )

    # 检查输出形状
    assert y_triton.shape == (
        B,
        T,
        N,
    ), f"Shape mismatch: {y_triton.shape} vs ({B},{T},{N})"
    print("Shape verification passed for 3D input.")


def single_test(
    M,
    N,
    weight_mode,
    x_mode,
    mode="triton",
    dtype=torch.float32,
    eps=1e-5,
    atol_float16=1e-3,
    atol_float32=1e-5,
    device_synchronize=None,
):
    """单个测试用例，方便调试"""
    if weight_mode == "ones":
        weight = torch.ones(N, dtype=dtype, device=DEVICE)
    elif weight_mode == "random":
        weight = torch.rand(N, dtype=dtype, device=DEVICE) * 2 - 1
    else:
        raise ValueError(f"Unknown weight_mode: {weight_mode}")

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

    print(f"Testing: mode={mode} x.shape={x.shape} dtype={dtype}")
    y_triton = run_kernel(x, weight, eps, mode)

    if device_synchronize is not None:
        device_synchronize()

    try:
        y_torch = torch.nn.functional.rms_norm(x, (N,), weight, eps)
        using_native = True
    except (AttributeError, TypeError):
        y_torch, _ = rms_norm_torch(x, weight, eps)
        using_native = False

    if device_synchronize is not None:
        device_synchronize()

    err = compute_error(y_triton, y_torch)
    atol = atol_float16 if dtype == torch.float16 else atol_float32
    passed = err["max_abs_err"] < atol

    status = "✓" if passed else "✗"
    print(
        f"{status} {dtype} M={M:<5} N={N:<5} weight={weight_mode:<7} x={x_mode:<7} "
        f"max_abs_err={err['max_abs_err']:.3e} (atol={atol})"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RMSNorm Precision Test")
    parser.add_argument(
        "--mode",
        type=str,
        default="triton",
        choices=["triton", "triton-optim"],
        help="Kernel version to test: 'triton' (original) or 'triton-optim' (optimized)",
    )
    args = parser.parse_args()
    mode = args.mode

    # 设备同步函数
    if DEVICE == "cuda":
        device_synchronize = torch.cuda.synchronize
    elif DEVICE == "npu":
        device_synchronize = torch.npu.synchronize
    else:
        raise RuntimeError("Triton Ops need run in GPU/NPU")

    print(f"Running precision tests with mode: {mode}")
    print(f"Device: {DEVICE}")

    # 1. 定义 2D 测试配置（M, N, dtype, weight_mode, x_mode）
    Ms = [1, 16, 128, 157, 1024, 65536]
    Ns = [128, 256, 512, 777, 1024, 2048, 4096, 8192]

    dtypes = [torch.float32, torch.float16]
    weight_modes = ["ones", "random"]
    x_modes = ["random", "zeros", "ones", "large"]

    configs = list(itertools.product(Ms, Ns, dtypes, weight_modes, x_modes))
    print(
        f"Total 2D precision test cases: {len(configs)} "
        f"(some may be skipped due to kernel limitations)"
    )

    # 2. 运行 2D 精度测试
    results = test_precision_2d(
        configs,
        mode=mode,
        eps=1e-5,
        device_synchronize=device_synchronize,
    )

    # 3. 打印失败案例
    failed = [r for r in results if not r["passed"]]
    if failed:
        print("\n========== Failed Cases (2D) ==========")
        for f in failed:
            print(
                f"  mode={f['mode']} {f['dtype']} M={f['M']} N={f['N']} "
                f"weight={f['weight']} x={f['x']} "
                f"max_abs_err={f['max_abs_err']:.3e}"
            )
    else:
        print("\nAll 2D precision tests passed!")

    # 4. 测试多维输入（1D, 3D）
    test_multidim_inputs(mode=mode)

    print(f"\n========== All tests completed (mode={mode}) ==========")
