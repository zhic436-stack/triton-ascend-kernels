import sys
import os
from typing import Optional
import pytest
import torch
import triton
import triton.language as tl
import torch_npu

sys.path.append("..")
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from test_common import (
    convert_tensor_with_device_type,
    profiling_test,
    validate_cmp,
    cal_precision,
    compare_data_precision,
)


@triton.jit
def _fwd_kernel_stage2_1d(
    Mid_O,
    Out,
    lse,
    B_Seqlen,
    stride_mid_ob,
    stride_mid_oh,
    stride_mid_os,
    stride_obs,
    stride_oh,
    stride_lse_bs,
    NUM_KV_SPLITS: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    Lv: tl.constexpr,
    NUM_HEADS: tl.constexpr,
):
    pid = tl.program_id(0)

    cur_batch = pid // NUM_HEADS
    cur_head = pid % NUM_HEADS

    cur_batch_seq_len = tl.load(B_Seqlen + cur_batch)

    offs_d = tl.arange(0, BLOCK_DV)
    mask_d = offs_d < Lv

    e_sum = 0.0
    e_max = -float("inf")
    acc = tl.zeros([BLOCK_DV], dtype=tl.float32)

    base_offs = cur_batch * stride_mid_ob + cur_head * stride_mid_oh
    offs_v = base_offs + offs_d
    offs_logic = base_offs + Lv

    kv_len_per_split = tl.cdiv(cur_batch_seq_len, NUM_KV_SPLITS)

    for split_kv_id in tl.range(0, NUM_KV_SPLITS):
        split_kv_start = kv_len_per_split * split_kv_id
        split_kv_end = tl.minimum(split_kv_start + kv_len_per_split, cur_batch_seq_len)

        if split_kv_end > split_kv_start:
            tv = tl.load(
                Mid_O + offs_v + split_kv_id * stride_mid_os, mask=mask_d, other=0.0
            )
            tlogic = tl.load(Mid_O + offs_logic + split_kv_id * stride_mid_os)

            n_e_max = tl.maximum(tlogic, e_max)
            re_scale = tl.exp(e_max - n_e_max)
            exp_logic = tl.exp(tlogic - n_e_max)

            acc = acc * re_scale + exp_logic * tv
            e_sum = e_sum * re_scale + exp_logic
            e_max = n_e_max

    tl.store(
        Out + cur_batch * stride_obs + cur_head * stride_oh + offs_d,
        acc / e_sum,
        mask=mask_d,
    )
    tl.store(
        lse + cur_batch * stride_lse_bs + cur_head,
        e_max + tl.log(e_sum),
    )


def launch_fwd_kernel_stage2(input_data):
    batch = input_data["batch"]
    num_heads = input_data["NUM_HEADS"]
    grid = (batch * num_heads,)
    kernel_args = {k: v for k, v in input_data.items() if k != "batch"}
    _fwd_kernel_stage2_1d[grid](**kernel_args)
    return


def fn_triton(data, input_data):
    launch_fwd_kernel_stage2(input_data)
    return


@pytest.mark.functiontest
def test_context_fwd_kernel(ptfile_path):
    try:
        data = torch.load(
            ptfile_path, map_location=torch.device("cpu"), weights_only=False
        )
    except Exception as e:
        pytest.fail(f"load file {ptfile_path} failed: {str(e)}")

    input_data = convert_tensor_with_device_type(data["input_data"], device_type="npu")

    if "o" in input_data:
        input_data["Out"] = input_data.pop("o")

    batch = data["grid"][0]
    num_heads = data["grid"][1]
    input_data["NUM_HEADS"] = num_heads
    input_data["batch"] = batch

    fn_triton(data, input_data)

    gpu_output = data["gpu_output"]
    if "o" in gpu_output:
        gpu_output["Out"] = gpu_output.pop("o")

    try:
        compare_data_precision(gpu_output, input_data, device_type="cpu")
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

    if "o" in input_data:
        input_data["Out"] = input_data.pop("o")

    batch = data["grid"][0]
    num_heads = data["grid"][1]
    input_data["NUM_HEADS"] = num_heads
    input_data["batch"] = batch

    profiling_test(fn_triton, (data, input_data))


if __name__ == "__main__":
    test_context_fwd_kernel("test_fwd_kernel_stage2_v2.pt")
    test_perf("test_fwd_kernel_stage2_v2.pt")
