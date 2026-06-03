# -*- coding: utf-8 -*-
# MSELoss测试用例，仅跑单个shape用于性能数据采集

import sys
import logging
import torch
import torch.nn as nn

logging.basicConfig(level=logging.INFO)
sys.path.append("../kernel/")
from mse_loss import mse_loss, DEVICE


def test_mse_loss_with_shape(shape, dtype, backend):
    logging.info(f"{'='*60}")
    logging.info(f"Testing with dtype: {dtype}, shape: {shape}, backend: {backend}")
    logging.info(f"{'='*60}")

    x = torch.rand(shape, device=DEVICE, dtype=dtype) * 2 - 1
    y = torch.rand(shape, device=DEVICE, dtype=dtype) * 2 - 1

    # reductions = ["none", "mean", "sum"]
    reductions = ["mean"]
    for reduction in reductions:
        logging.info(f"--- Test reduction='{reduction}' ---")
        if backend == "triton":
            output_triton = mse_loss(x, y, reduction=reduction)
            logging.info(f"output_triton: {output_triton}")
        else:
            output_torch = nn.MSELoss(reduction=reduction)(x, y)
            logging.info(f"output_torch: {output_torch}")


def parse_shape(shape_str):
    shape_str = shape_str.strip()
    if shape_str.startswith("(") and shape_str.endswith(")"):
        parts = shape_str[1:-1].split(",")
        shape = []
        for p in parts:
            p = p.strip()
            if "**" in p or "*" in p:
                val = eval(p)
                shape.append(val)
            else:
                shape.append(int(p))
        return tuple(shape)
    else:
        return (int(eval(shape_str)),)


def main():
    logging.info(f"Device: {DEVICE}")

    if len(sys.argv) < 3:
        logging.error(
            "Usage: python3 test_benchmark_mse_loss_OneShape.py <shape> <backend>"
        )
        logging.error(
            "  <shape>: Shape of input tensors, e.g., '2**20', '(2**10, 2**6)', '(1024, 64)'"
        )
        logging.error("  <backend>: Execution backend, 'triton' or 'torch'")
        logging.error("Examples:")
        logging.error("  python3 test_benchmark_mse_loss_OneShape.py '2**20' triton")
        logging.error(
            "  python3 test_benchmark_mse_loss_OneShape.py '(1024, 64)' torch"
        )
        sys.exit(1)

    shape_str = sys.argv[1]
    backend = sys.argv[2].lower()

    if backend not in ["triton", "torch"]:
        logging.error(f"Invalid backend: {backend}, must be 'triton' or 'torch'")
        sys.exit(1)

    try:
        shape = parse_shape(shape_str)
    except Exception as e:
        logging.error(f"Failed to parse shape: {shape_str}")
        logging.error(f"Error: {e}")
        sys.exit(1)

    dtype = torch.float32

    logging.info(f"\nTest case: shape={shape}, dtype={dtype}, backend={backend}")
    test_mse_loss_with_shape(shape, dtype, backend)


if __name__ == "__main__":
    main()
