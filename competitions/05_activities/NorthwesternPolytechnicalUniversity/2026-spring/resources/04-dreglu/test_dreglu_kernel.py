import sys

import pytest
import torch
import triton
import triton.language as tl
import torch_npu

sys.path.append("..")
from test_common import (
    convert_tensor_with_device_type,
    profiling_test,
    validate_cmp,
    cal_precision,
    compare_data_precision,
)


@triton.jit
def dreglu_kernel(
    grad_output_ptr,
    input_ptr,
    grad_input_ptr,
    M,
    N,
    stride_grad_out_m,
    stride_grad_out_n,
    stride_in_m,
    stride_in_n,
    stride_grad_in_m,
    stride_grad_in_n,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    grad_output_ptr += (
        offs_m[:, None] * stride_grad_out_m + offs_n[None, :] * stride_grad_out_n
    )
    input_ptr_a = (
        input_ptr + offs_m[:, None] * stride_in_m + offs_n[None, :] * stride_in_n
    )
    input_ptr_b = (
        input_ptr + offs_m[:, None] * stride_in_m + (offs_n[None, :] + N) * stride_in_n
    )
    grad_input_ptr_a = (
        grad_input_ptr
        + offs_m[:, None] * stride_grad_in_m
        + offs_n[None, :] * stride_grad_in_n
    )
    grad_input_ptr_b = (
        grad_input_ptr
        + offs_m[:, None] * stride_grad_in_m
        + (offs_n[None, :] + N) * stride_grad_in_n
    )
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    grad_out = tl.load(grad_output_ptr, mask=mask, other=0.0)
    block_a = tl.load(input_ptr_a, mask=mask, other=0.0)
    block_b = tl.load(input_ptr_b, mask=mask, other=0.0)
    relu_a = tl.maximum(block_a, 0.0)
    d_relu_a = tl.where(block_a > 0, 1.0, 0.0)
    grad_a = grad_out * d_relu_a * block_b
    grad_b = grad_out * relu_a
    tl.store(grad_input_ptr_a, grad_a, mask=mask)
    tl.store(grad_input_ptr_b, grad_b, mask=mask)


def fn_triton(data, input_data):
    dreglu_kernel[data["grid"]](**input_data)
    return


@pytest.mark.functiontest
def test_context_kernel(ptfile_path):
    try:
        data = torch.load(
            ptfile_path, map_location=torch.device("cpu"), weights_only=False
        )
    except Exception as e:
        pytest.fail(f"load file {ptfile_path} failed: {str(e)}")

    input_data = convert_tensor_with_device_type(data["input_data"], device_type="npu")

    fn_triton(data, input_data)

    try:
        compare_data_precision(data["gpu_output"], input_data, device_type="cpu")
        print("pass")
    except ValueError as e:
        pytest.fail(f"The testcase failed")


@pytest.mark.perftest
def test_perf(ptfile_path):
    try:
        data = torch.load(
            ptfile_path, map_location=torch.device("cpu"), weights_only=False
        )
    except Exception as e:
        pytest.fail(f"load file {ptfile_path} failed: {str(e)}")

    input_data = convert_tensor_with_device_type(data["input_data"], device_type="npu")
    profiling_test(fn_triton, (data, input_data))


if __name__ == "__main__":
    test_context_kernel("dreglu_kernel.pt")
