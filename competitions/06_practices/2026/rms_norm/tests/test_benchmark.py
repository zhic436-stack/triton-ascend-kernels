import sys
import math
from pathlib import Path

import torch
import triton

sys.path.append(str(Path(__file__).parents[1]))
sys.path.append(str(Path(__file__).parents[2]))
from kernel.rms_norm import rms_norm
from kernel.rms_norm_optim import rms_norm_optim
from utils.utils import get_device

DEVICE = get_device()


def benchmark(shape, N, dtype, provider="triton", eps=1e-5):
    """测前向延迟，返回平均 ms 和 GB/s

    Args:
        shape: 输入形状 (支持 2D 或多维)
        N:    特征维度大小 (最后一维)
        dtype: 数据类型
        provider: "triton" | "triton-optim" | "torch" | "torch_npu"
        eps:   epsilon
    """
    weight = torch.rand(N, dtype=dtype, device=DEVICE)
    x = torch.randn(shape, dtype=dtype, device=DEVICE) * 0.5 - 2.3

    if DEVICE == "npu":
        sync = torch.npu.synchronize
    else:
        sync = torch.cuda.synchronize

    if provider == "triton":

        def fn():
            out, _ = rms_norm(x, weight, eps)
            return out

    elif provider == "triton-optim":

        def fn():
            out = rms_norm_optim(x, weight, eps)
            return out

    elif provider == "torch":

        def fn():
            out = torch.nn.functional.rms_norm(x, (N,), weight, eps)
            return out

    elif provider == "torch_npu":
        import torch_npu

        def fn():
            out = torch_npu.npu_rms_norm(x, weight, eps)
            return out

    else:
        raise ValueError(f"Unknown provider: {provider}")

    # 预热 + 首次编译
    for _ in range(10):
        try:
            _ = fn()
        except Exception as e:
            raise RuntimeError(
                f"Preheating call failed for provider={provider}, shape={shape}: {e}"
            ) from e

    # 测时
    ms = triton.testing.do_bench(fn, rep=100, quantiles=None)

    # 带宽：读 x + 读 weight + 写 y ≈ 2 * numel * element_size
    bytes_per_iter = 2 * x.numel() * x.element_size()
    gbps = bytes_per_iter / 1e9 / (ms / 1000)
    return ms, gbps


def run_benchmarks():
    """对多种 2D 和多维配置进行性能测试，对比所有 provider 并打印结果"""
    configs_2d = [
        (768, 1, torch.float32),
        (1, 768, torch.float32),
        (32, 32, torch.float16),
        (32, 65, torch.float16),
        (128, 768, torch.float32),
        (128, 768, torch.float16),
        (157, 1011, torch.float32),
        (157, 1011, torch.float16),
        (1024, 768, torch.float32),
        (1024, 768, torch.float16),
        (1024, 512, torch.float16),
        (1024, 512, torch.float32),
        (4096, 1024, torch.float32),
        (4096, 1024, torch.float16),
        (1024, 4096, torch.float32),
        (1024, 4096, torch.float16),
        (1024, 8192, torch.float16),  # float32 会超 64KB (原始 kernel)
        (8192, 4096, torch.float16),
        (8192, 4096, torch.float32),
        (16666, 4096, torch.float16),
        (25672, 4096, torch.float16),
        (25672, 4096, torch.float32),
        (65536, 4096, torch.float16),
        (102555, 1024, torch.float16),
    ]

    configs_multidim = [
        ((6, 1024, 256), 256, torch.float32),
        ((12, 1, 2048, 1024), 1024, torch.float16),
        ((7, 777, 231, 2, 77), 77, torch.float32),
        ((216, 8, 8192), 8192, torch.float32),
    ]

    # 检查 torch_npu 是否可用
    try:
        import torch_npu

        has_torch_npu = True
        try:
            _ = torch_npu.npu_rms_norm
            has_npu_rms_norm = True
        except AttributeError:
            has_npu_rms_norm = False
    except ImportError:
        has_torch_npu = False
        has_npu_rms_norm = False

    providers = ["triton", "triton-optim", "torch"]
    if has_torch_npu and has_npu_rms_norm and DEVICE == "npu":
        providers.append("torch_npu")

    # 表头缩写: T=triton, TO=triton-optim, P=torch(pytorch), N=torch_npu
    ABBREV = {
        "triton": "trit",
        "triton-optim": "t-opt",
        "torch": "torch",
        "torch_npu": "t_npu",
    }
    header_cols = []
    col_widths = []
    for p in providers:
        a = ABBREV.get(p, p[:5])
        header_cols.append(f"{a}_ms")
        col_widths.append(9)
        header_cols.append(f"{a}_GBs")
        col_widths.append(10)
    # 加速比列 (相对于 torch)
    for p in providers:
        if p != "torch":
            a = ABBREV.get(p, p[:5])
            header_cols.append(f"{a}/torch")
            col_widths.append(9)

    header = " ".join(f"{h:<{w}}" for h, w in zip(header_cols, col_widths))
    sep = "=" * len(header)

    # ===== 2D Benchmarks =====
    print("\n========== Performance Benchmark (2D) ==========")
    print(f"{'M':<6} {'N':<6} {'dtype':<8} {header}")
    print(sep)

    for M, N, dtype in configs_2d:
        # 原始 triton 模式：feature dim 超过 64KB 或 grid > 65536 时跳过
        triton_unsupported = N * torch.finfo(dtype).bits // 8 > 65536 or (
            DEVICE == "npu" and M >= 65536
        )

        results = {}
        for p in providers:
            if p == "triton" and triton_unsupported:
                results[p] = (0.0, 0.0)
            else:
                try:
                    results[p] = benchmark((M, N), N, dtype, p)
                except Exception as e:
                    print(f"  [SKIP] provider={p} M={M} N={N}: {e}")
                    results[p] = (0.0, 0.0)

        # 构建输出行
        row_vals = []
        for p in providers:
            ms, gbps = results[p]
            row_vals.append(ms)
            row_vals.append(gbps)

        ms_torch = results.get("torch", (0.0, 0.0))[0]
        for p in providers:
            if p != "torch":
                ms_p = results[p][0]
                speedup = ms_torch / ms_p if ms_p > 0 else 0.0
                row_vals.append(speedup)

        fmt_parts = [f"{M:<6}", f"{N:<6}", f"{str(dtype).split('.')[-1]:<8}"]
        for val, w in zip(row_vals, col_widths):
            fmt_parts.append(
                f"{val:<{w}.3f}" if isinstance(val, float) else f"{str(val):<{w}}"
            )
        print(" ".join(fmt_parts))

    # ===== Multi-Dim Benchmarks =====
    print("\n========== Performance Benchmark (Multi-Dim) ==========")
    print(f"{'shape':<24} {'dtype':<8} {header}")
    print(sep)

    for shape, N, dtype in configs_multidim:
        triton_unsupported = N * torch.finfo(dtype).bits // 8 > 65536 or (
            DEVICE == "npu" and math.prod(shape) // N >= 65536
        )

        results = {}
        for p in providers:
            if p == "triton" and triton_unsupported:
                results[p] = (0.0, 0.0)
            else:
                try:
                    results[p] = benchmark(shape, N, dtype, p)
                except Exception as e:
                    print(f"  [SKIP] provider={p} shape={shape}: {e}")
                    results[p] = (0.0, 0.0)

        row_vals = []
        for p in providers:
            ms, gbps = results[p]
            row_vals.append(ms)
            row_vals.append(gbps)

        ms_torch = results.get("torch", (0.0, 0.0))[0]
        for p in providers:
            if p != "torch":
                ms_p = results[p][0]
                speedup = ms_torch / ms_p if ms_p > 0 else 0.0
                row_vals.append(speedup)

        fmt_parts = [f"{str(shape):<24}", f"{str(dtype).split('.')[-1]:<8}"]
        for val, w in zip(row_vals, col_widths):
            fmt_parts.append(
                f"{val:<{w}.3f}" if isinstance(val, float) else f"{str(val):<{w}}"
            )
        print(" ".join(fmt_parts))

    # ===== Summary =====
    print(f"\nProviders tested: {providers}")
    print(
        "Legend: T=triton(original), TO=triton-optim(optimized), P=torch(pytorch), N=torch_npu"
    )


if __name__ == "__main__":
    if DEVICE == "cuda":
        device_synchronize = torch.cuda.synchronize
    elif DEVICE == "npu":
        device_synchronize = torch.npu.synchronize
    else:
        raise RuntimeError("Triton Ops need run in GPU/NPU")

    print(f"Device: {DEVICE}")
    run_benchmarks()
