# -*- coding: utf-8 -*-
# MSELoss 性能测试

import sys
import logging
import torch
import torch.nn as nn
import triton

logging.basicConfig(level=logging.INFO)
sys.path.append("../kernel/")
from mse_loss import mse_loss, DEVICE


def bandwidth(ms, x):
    """
    计算带宽，单位为 GB/s
    """
    return 2 * x.numel() * x.element_size() * 1e-9 / (ms * 1e-3)


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["size"],
        x_vals=[2**i for i in range(10, 23, 1)],
        x_log=True,
        line_arg="provider",
        line_vals=["triton", "torch"],
        line_names=["Triton", "Torch"],
        styles=[("blue", "-"), ("green", "-")],
        ylabel="GB/s",
        plot_name="mse-loss-performance",
        args={},
    )
)
def benchmark(size, provider):
    shape = (size,)
    x = torch.rand(shape, device=DEVICE, dtype=torch.float32)
    y = torch.rand(shape, device=DEVICE, dtype=torch.float32)
    quantiles = [0.5, 0.2, 0.8]

    if provider == "torch":
        ms, min_ms, max_ms = triton.testing.do_bench(
            lambda: nn.MSELoss(reduction="mean")(x, y),
            quantiles=quantiles,
        )
    if provider == "triton":
        ms, min_ms, max_ms = triton.testing.do_bench(
            lambda: mse_loss(x, y, reduction="mean"),
            quantiles=quantiles,
        )

    return bandwidth(ms, x), bandwidth(max_ms, x), bandwidth(min_ms, x)


if __name__ == "__main__":
    logging.info("=" * 60)
    logging.info("MSELoss Performance Benchmark")
    logging.info("=" * 60)
    logging.info(f"Device: {DEVICE}")

    benchmark.run(print_data=True, show_plots=False, save_path="../perf_results/")
