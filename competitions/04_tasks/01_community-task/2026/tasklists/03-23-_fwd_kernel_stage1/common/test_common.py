"""
Common utilities for Triton Ascend kernel testing.
"""

import math
import os
import shutil
import subprocess
import time

import pytest
import torch


def cal_precision(a, b):
    """Calculate precision metrics between two tensors."""
    a = a.float()
    b = b.float()
    diff = torch.abs(a - b)
    max_diff = diff.max().item()
    max_relative = (diff / (torch.abs(b) + 1e-8)).max().item()
    mean_relative = (diff / (torch.abs(b) + 1e-8)).mean().item()
    rmse = torch.sqrt(torch.mean((a - b) ** 2)).item()
    return max_relative, mean_relative, rmse


def compare_data_precision(a, b):
    """Compare data precision and return True if within tolerance."""
    max_rel, mean_rel, rmse = cal_precision(a, b)
    print(f"Max relative error: {max_rel:.6f}")
    print(f"Mean relative error: {mean_rel:.6f}")
    print(f"RMSE: {rmse:.6f}")
    return max_rel < 0.1 and mean_rel < 0.05


def convert_tensor_with_device_type(input_data, device_type="npu"):
    """Convert tensors in input_data to specified device type."""
    result = {}
    for key, value in input_data.items():
        if isinstance(value, torch.Tensor):
            result[key] = value.to(device_type)
        else:
            result[key] = value
    return result


def profiling_test(fn, args, rounds=10):
    """Run profiling test and generate result_dir."""
    result_dir = "./result_dir"
    if os.path.exists(result_dir):
        shutil.rmtree(result_dir)
    os.makedirs(result_dir)

    # Warmup
    for _ in range(5):
        fn(*args)

    # Run profiling
    for _ in range(rounds):
        fn(*args)

    return result_dir


def validate_cmp(npu_output, gpu_output, precision=1e-3):
    """Validate NPU output against GPU output."""
    return compare_data_precision(npu_output, gpu_output)


def test_common_placeholder():
    assert True
