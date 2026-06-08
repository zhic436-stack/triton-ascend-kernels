# coding=utf-8
import os
import sys

import pytest
import torch
import torch_npu
import triton
import triton.language as tl

sys.path.append("..")
from test_common import (
    convert_tensor_with_device_type,
    profiling_test,
    validate_cmp,
    cal_precision,
    compare_data_precision,
)

NPU_NUM_CORE = 48
NUM_CORE = tl.constexpr(NPU_NUM_CORE)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_TASK": 4}),
        triton.Config({"BLOCK_TASK": 8}),
        triton.Config({"BLOCK_TASK": 16}),
    ],
    key=["lses_stride_N", "lses_stride_H"],
)
@triton.jit
def _correct_attn_cp_out_kernel(
    outputs_ptr,
    new_output_ptr,
    lses_ptr,
    vlse_ptr,
    outputs_stride_B,
    outputs_stride_H,
    outputs_stride_D,
    lses_stride_N,
    lses_stride_B,
    lses_stride_H,
    lse_idx,
    BLOCK_TASK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    N_ROUNDED: tl.constexpr,
    IS_BASE_E: tl.constexpr,
):
    """
    Apply the all-gathered lses to correct each local rank's attention
    output. we still need perform a cross-rank reduction to obtain the
    final attention output.

    Args:
        outputs_ptr (triton.PointerType):
            Pointer to input tensor of shape [ B, H, D ]
        lses_ptr (triton.PointerType):
            Pointer to input tensor of shape [ N, B, H ]
        new_output_ptr (triton.PointerType):
            Pointer to output tensor of shape [ B, H, D ]
        vlse_ptr (triton.PointerType):
            Pointer to output tensor of shape [ B, H ]
    """
    pid = tl.program_id(axis=0)
    num_tasks = lses_stride_N // lses_stride_H

    NEG_INF = -float("inf")
    LOG2E = 1.4426950408889634
    LN2 = 0.6931471805599453

    task_offsets = tl.arange(0, BLOCK_TASK)
    output_block_offsets = (task_offsets * outputs_stride_H)[:, None] + tl.arange(
        0, HEAD_DIM
    )[None, :]
    lse_row_offsets = tl.arange(0, N_ROUNDED)[:, None] * lses_stride_N
    lse_idx_mat = tl.full((1, BLOCK_TASK), lse_idx, tl.int32)
    num_task_blocks = (num_tasks + BLOCK_TASK - 1) // BLOCK_TASK
    task_start_init = pid * BLOCK_TASK
    task_start_step = NUM_CORE * BLOCK_TASK

    if num_task_blocks * BLOCK_TASK == num_tasks:
        for task_start in range(task_start_init, num_tasks, task_start_step):
            lse_base_ptr = lses_ptr + task_start
            vlse_base_ptr = vlse_ptr + task_start
            output_base_ptr = outputs_ptr + task_start * outputs_stride_H
            new_output_base_ptr = new_output_ptr + task_start * outputs_stride_H
            output = tl.load(output_base_ptr + output_block_offsets)
            lse_offsets = task_offsets[None, :] + lse_row_offsets
            lse_vec = tl.load(lse_base_ptr + lse_offsets)
            lse_vec = tl.where(lse_vec < float("inf"), lse_vec, NEG_INF)

            if IS_BASE_E:
                lse_vec = lse_vec * LOG2E

            lse_max = tl.max(lse_vec, axis=0)
            has_valid = lse_max > NEG_INF
            lse_max = tl.where(has_valid, lse_max, 0.0)
            lse_shifted = lse_vec - lse_max
            exp_lse = tl.exp2(lse_shifted)
            sum_exp_lse = tl.sum(exp_lse, axis=0)
            lse = lse_max + tl.log2(sum_exp_lse)
            if IS_BASE_E:
                lse = lse * LN2

            factor_num = tl.gather(exp_lse, lse_idx_mat, 0).view((BLOCK_TASK,))
            factor = tl.where(has_valid, factor_num / sum_exp_lse, 0.0)
            tl.store(vlse_base_ptr + task_offsets, lse)

            output = output * factor[:, None]
            tl.store(new_output_base_ptr + output_block_offsets, output)
    else:
        for task_start in range(task_start_init, num_tasks, task_start_step):
            lse_base_ptr = lses_ptr + task_start
            vlse_base_ptr = vlse_ptr + task_start
            output_base_ptr = outputs_ptr + task_start * outputs_stride_H
            new_output_base_ptr = new_output_ptr + task_start * outputs_stride_H
            task_mask = task_start + task_offsets < num_tasks
            lse_offsets = task_offsets[None, :] + lse_row_offsets
            lse_vec = tl.load(
                lse_base_ptr + lse_offsets,
                mask=task_mask[None, :],
                other=NEG_INF,
                care_padding=False,
            )
            lse_vec = tl.where(lse_vec < float("inf"), lse_vec, NEG_INF)

            if IS_BASE_E:
                lse_vec = lse_vec * LOG2E

            lse_max = tl.max(lse_vec, axis=0)
            has_valid = lse_max > NEG_INF
            lse_max = tl.where(has_valid, lse_max, 0.0)
            lse_shifted = lse_vec - lse_max
            exp_lse = tl.exp2(lse_shifted)
            sum_exp_lse = tl.sum(exp_lse, axis=0)
            lse = lse_max + tl.log2(sum_exp_lse)
            if IS_BASE_E:
                lse = lse * LN2

            factor_num = tl.gather(exp_lse, lse_idx_mat, 0).view((BLOCK_TASK,))
            factor = tl.where(has_valid, factor_num / tl.maximum(sum_exp_lse, 1.0), 0.0)
            tl.store(vlse_base_ptr + task_offsets, lse, mask=task_mask)

            output = tl.load(
                output_base_ptr + output_block_offsets,
                mask=task_mask[:, None],
                other=0.0,
                care_padding=False,
            )
            output = output * factor[:, None]
            tl.store(
                new_output_base_ptr + output_block_offsets,
                output,
                mask=task_mask[:, None],
            )


def _get_grid_size(META, num_tasks):
    return (
        max(
            1,
            min(
                NPU_NUM_CORE, (num_tasks + META["BLOCK_TASK"] - 1) // META["BLOCK_TASK"]
            ),
        ),
        1,
        1,
    )


def launch_correct_attn_cp_out_kernel(input_data):
    num_tasks = int(input_data["lses_stride_N"]) // int(input_data["lses_stride_H"])
    grid = _get_grid_size
    _correct_attn_cp_out_kernel[grid](**input_data)


def fn_triton(data, input_data):
    # 调用 kernel
    launch_correct_attn_cp_out_kernel(input_data)
    return


@pytest.mark.functiontest
def test_kernel(ptfile_path):
    try:
        data = torch.load(
            ptfile_path, map_location=torch.device("cpu"), weights_only=False
        )
    except Exception as e:
        pytest.fail(f"load file {ptfile_path} failed: {str(e)}")

    input_data = convert_tensor_with_device_type(data["input_data"], device_type="npu")
    launch_correct_attn_cp_out_kernel(input_data)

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
    test_kernel("_correct_attn_cp_out_kernel_v2.pt")
