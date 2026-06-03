# -*- coding: utf-8 -*-
# MSELoss 性能测试

import sys
import logging
import torch
import torch.nn as nn
import torch_npu
import triton

logging.basicConfig(level=logging.INFO)
sys.path.append("../kernel/")
from mse_loss import mse_loss, DEVICE


def bandwidth(ms, x):
    """
    计算带宽，单位为 GB/s
    """
    return 2 * x.numel() * x.element_size() * 1e-9 / (ms * 1e-3)


def benchmark(size, provider):
    shape = (size,)
    x = torch.rand(shape, device=DEVICE, dtype=torch.float32)
    y = torch.rand(shape, device=DEVICE, dtype=torch.float32)
    rep = 500  # 重复次数

    if provider == "torch":

        def fn():
            return nn.MSELoss(reduction="mean")(x, y)

    elif provider == "triton":

        def fn():
            return mse_loss(x, y, reduction="mean")

    else:
        raise ValueError(f"Unknown provider: {provider}")

    # 预热
    for _ in range(10):
        try:
            _ = fn()
        except Exception as e:
            logging.error(f"Error in prewarm: {e}")

    ms = triton.testing.do_bench(fn, rep=rep, quantiles=None)
    gbps = bandwidth(ms, x)
    return ms, gbps


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["size"],
        x_vals=[2**i for i in range(10, 26, 1)],
        x_log=True,
        line_arg="provider",
        line_vals=["triton", "torch"],
        line_names=["Triton", "Torch"],
        styles=[("blue", "-"), ("green", "-")],
        ylabel="GB/s",
        plot_name="mse-loss-bandwidth",
        args={},
    )
)
def benchmark_bandwidth(size, provider):
    ms, gbps = benchmark(size, provider)
    return gbps


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["size"],
        x_vals=[2**i for i in range(10, 26, 1)],
        x_log=True,
        line_arg="provider",
        line_vals=["triton", "torch"],
        line_names=["Triton", "Torch"],
        styles=[("blue", "-"), ("green", "-")],
        ylabel="ms",
        plot_name="mse-loss-time",
        args={},
    )
)
def benchmark_time(size, provider):
    ms, gbps = benchmark(size, provider)
    return ms


if __name__ == "__main__":
    logging.info("=" * 60)
    logging.info("MSELoss Performance Benchmark")
    logging.info("=" * 60)
    logging.info(f"Device: {DEVICE}")

    benchmark_bandwidth.run(
        print_data=True, show_plots=False, save_path="../perf_bandwidth/"
    )
    benchmark_time.run(print_data=True, show_plots=False, save_path="../perf_time/")
