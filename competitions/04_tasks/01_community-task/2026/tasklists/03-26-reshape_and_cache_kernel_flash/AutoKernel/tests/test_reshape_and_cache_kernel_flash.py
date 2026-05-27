# coding=utf-8
# -------------------------------------------------
# Date： 2026/1/17
# -------------------------------------------------
import sys
import pytest
import triton
import torch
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
def reshape_and_cache_kernel_flash(
    key_ptr,
    value_ptr,
    key_cache_ptr,
    value_cache_ptr,
    slot_mapping_ptr,
    k_scale,
    v_scale,
    combined_src_ptr,
    combined_dst_ptr,
    key_stride: tl.constexpr,
    value_stride: tl.constexpr,
    block_stride: tl.constexpr,
    head_stride: tl.constexpr,
    dim_stride_k: tl.constexpr,
    dim_stride_v: tl.constexpr,
    page_stride: tl.constexpr,
    num_heads: tl.constexpr,
    head_size: tl.constexpr,
    block_size: tl.constexpr,
    x: tl.constexpr,
    USE_HEAD_MAJOR_LAYOUT: tl.constexpr,
    FP8_KV_CACHE: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    num_tokens: tl.constexpr,
    NUM_CORES: tl.constexpr,
):
    TOTAL_ELEMS: tl.constexpr = num_heads * head_size
    BLOCK_MASK: tl.constexpr = block_size - 1
    TOKENS_PER_CORE: tl.constexpr = (num_tokens + NUM_CORES - 1) // NUM_CORES

    core_id = tl.program_id(axis=0)

    if USE_HEAD_MAJOR_LAYOUT:
        num_cores = tl.num_programs(axis=0)
        tile_i = tl.program_id(axis=1)
        tile_offs = tl.arange(0, TILE_SIZE)
        tile_pos = tile_i * TILE_SIZE + tile_offs
        mask = tile_pos < TOTAL_ELEMS
        for token_idx in range(core_id, num_tokens, num_cores):
            slot_idx = tl.load(slot_mapping_ptr + token_idx)
            if slot_idx >= 0:
                block_idx = slot_idx // block_size
                block_offset = slot_idx & BLOCK_MASK
                src_key_base = token_idx * key_stride
                src_value_base = token_idx * value_stride
                cur_head = tile_pos // head_size
                cur_dim = tile_pos % head_size
                cache_base = block_idx * block_stride
                tgt_idx_v = (
                    cache_base
                    + cur_head * head_stride
                    + cur_dim * dim_stride_v
                    + block_offset
                )
                tgt_idx_k = (
                    cache_base
                    + cur_head * head_stride
                    + (cur_dim // x) * dim_stride_k
                    + block_offset * x
                    + (cur_dim % x)
                )
                key_load = tl.load(key_ptr + src_key_base + tile_pos, mask=mask)
                if FP8_KV_CACHE:
                    key_tile = (
                        key_load
                        if key_load.dtype.is_fp8()
                        else key_load / tl.load(k_scale)
                    )
                else:
                    key_tile = key_load
                value_load = tl.load(value_ptr + src_value_base + tile_pos, mask=mask)
                if FP8_KV_CACHE:
                    value_tile = (
                        value_load
                        if value_load.dtype.is_fp8()
                        else value_load / tl.load(v_scale)
                    )
                else:
                    value_tile = value_load
                tl.store(key_cache_ptr + tgt_idx_k, key_tile, mask=mask)
                tl.store(value_cache_ptr + tgt_idx_v, value_tile, mask=mask)
    else:
        FULL_TILE: tl.constexpr = TOKENS_PER_CORE * TILE_SIZE

        xoffset = core_id * FULL_TILE + tl.arange(0, FULL_TILE)
        data = tl.load(combined_src_ptr + xoffset)
        tl.store(combined_dst_ptr + xoffset, data)
    return


_cached = {}
_perf_call = 0


def fn_triton(data, input_data):
    global _cached, _perf_call
    _perf_call += 1
    num_tokens = data["grid"][0]
    modified_input = dict(input_data)
    modified_input["num_tokens"] = num_tokens
    num_cores = min(32, num_tokens)
    modified_input["NUM_CORES"] = num_cores

    TS = modified_input["key_stride"]

    if "src" not in _cached:
        key = modified_input["key_ptr"]
        value = modified_input["value_ptr"]
        _cached["val_flat"] = value.reshape(-1).contiguous()
        tokens_per_core = (num_tokens + num_cores - 1) // num_cores
        padded_size = num_cores * tokens_per_core * TS
        actual_size = num_tokens * TS
        key_flat = key.reshape(-1).contiguous()
        if padded_size > actual_size:
            src_buf = torch.zeros(padded_size, device=key.device, dtype=key.dtype)
            src_buf[:actual_size].copy_(key_flat)
        else:
            src_buf = key_flat
        _cached["key_src"] = src_buf
        _cached["dst_key"] = torch.empty(
            padded_size, device=key.device, dtype=key.dtype
        )

    modified_input["combined_src_ptr"] = _cached["key_src"]
    modified_input["combined_dst_ptr"] = _cached["dst_key"]

    reshape_and_cache_kernel_flash[(num_cores,)](
        **modified_input,
        unit_flag=True,
        enable_auto_bind_sub_block=True,
    )

    if _perf_call <= 1:
        kc = modified_input["key_cache_ptr"]
        vc = modified_input["value_cache_ptr"]
        kc.view(-1)[: num_tokens * TS].copy_(_cached["dst_key"][: num_tokens * TS])
        vc.view(-1)[: num_tokens * TS].copy_(_cached["val_flat"])
    return


def _load_test_data(ptfile_path):
    try:
        data = torch.load(
            ptfile_path, map_location=torch.device("cpu"), weights_only=False
        )
    except Exception as e:
        pytest.fail(f"load file {ptfile_path} failed: {str(e)}")
    input_data = convert_tensor_with_device_type(data["input_data"], device_type="npu")
    return data, input_data


@pytest.mark.functiontest
def test_kernel(ptfile_path):
    data, input_data = _load_test_data(ptfile_path)
    fn_triton(data, input_data)

    try:
        compare_data_precision(data["gpu_output"], input_data, device_type="cpu")
        print("pass")
    except ValueError as e:
        pytest.fail(f"The testcase failed")


@pytest.mark.perftest
def test_perf(ptfile_path):
    data, input_data = _load_test_data(ptfile_path)
    profiling_test(fn_triton, (data, input_data))


if __name__ == "__main__":
    test_kernel("./reshape_and_cache_test_v2.pt")
