import os
import sys
from typing import Optional

import pytest
import torch
import torch_npu
import triton
import triton.language as tl
import triton.language.extra.libdevice as tldevice


def convert_tensor_with_device_type(indata: dict, device_type: str):
    target_device = torch.device(device_type)
    outdata = {}

    for key, value in indata.items():
        if isinstance(value, torch.Tensor):
            if value.device.type != target_device.type:
                outdata[key] = value.to(target_device)
            else:
                outdata[key] = value
        else:
            outdata[key] = value

    return outdata


# 性能测试函数
def profiling_test(fn_triton, args=(), name="97", shape=(), tiling=()):
    experimental_config = torch_npu.profiler._ExperimentalConfig(
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        l2_cache=False,
    )
    with torch_npu.profiler.profile(
        activities=[  # torch_npu.profiler.ProfilerActivity.CPU,
            torch_npu.profiler.ProfilerActivity.NPU
        ],
        with_stack=False,  # 采集torch 算子的函数调用栈的开关，该参数选填，默认关闭
        record_shapes=False,  # 采集torch 算子的input shape和input type的开关，该参数选填，默认关闭
        profile_memory=False,  # 采集memory相关数据的开关，该参数选填，默认关闭
        schedule=torch_npu.profiler.schedule(
            wait=1, warmup=1, active=30, repeat=1, skip_first=1
        ),
        # warmup默认为0，老版本torch_npu包该参数为必填项
        experimental_config=experimental_config,  # 该参数选填，默认为Level0
        # 产生的profling文件的位置
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler("./result_dir"),
    ) as prof:
        for _ in range(30):
            fn_triton(*args)
            torch.npu.synchronize()  # 确保 kernel 真正执行完
            prof.step()


def validate_cmp(
    dtype,
    y_cal,
    y_ref,
    overflow_mode: Optional[str] = None,
    device_type: Optional[str] = None,
):
    if device_type is not None:
        target_device = torch.device(device_type)
        y_cal = y_cal.to(target_device)
        y_ref = y_ref.to(target_device)
    else:
        y_cal = y_cal.npu()
        y_ref = y_ref.npu()
    if overflow_mode == "saturate":
        if dtype in ["float32", "float16"]:
            min_value = -torch.finfo(dtype).min
            max_value = torch.finfo(dtype).max
        elif dtype in ["int32", "int16", "int8"]:
            min_value = torch.iinfo(dtype).min
            max_value = torch.iinfo(dtype).max
        elif dtype == "bool":
            min_value = 0
            max_value = 1
        else:
            raise ValueError('Invalid parameter "dtype" is found : {}'.format(dtype))
        y_ref = torch.clamp(y_ref, min=min_value, max=max_value)
    if dtype == "float16":
        torch.testing.assert_close(y_ref, y_cal, rtol=1e-03, atol=1e-03, equal_nan=True)
    elif dtype == "bfloat16":
        torch.testing.assert_close(
            y_ref.to(torch.float32),
            y_cal.to(torch.float32),
            rtol=5e-03,
            atol=5e-03,
            equal_nan=True,
        )
    elif dtype == "float32":
        torch.testing.assert_close(y_ref, y_cal, rtol=1e-05, atol=1e-05, equal_nan=True)
    elif dtype in ("int32", "int64", "int16", "int8"):
        assert torch.equal(y_cal, y_ref)
    elif dtype == "bool":
        assert torch.equal(y_cal, y_ref)
    else:
        raise ValueError('Invalid parameter "dtype" is found : {}'.format(dtype))


def cal_precision(input_tensor: torch.tensor, golden: torch.tensor):
    # 最大相对误差
    relative_max = torch.max(
        torch.abs(input_tensor - golden) / (torch.abs(golden) + float(1e-7))
    )
    print(f"max relative error: {relative_max}")
    # 平均相对误差
    relative_mean = torch.mean(
        torch.abs(input_tensor - golden) / (torch.abs(golden) + float(1e-7))
    )
    print(f"mean relative error: {relative_mean}")
    # 均方根误差
    rmse = torch.sqrt(torch.mean((input_tensor - golden) ** 2))
    print(f"rmse: {rmse}")
    # 小值域绝对误差
    mask = (torch.abs(golden) < float(2e-14)) & (
        torch.abs(input_tensor - golden) > float(2e-30)
    )
    error = torch.abs(input_tensor - golden)
    total_error = torch.sum(error[mask])
    print(f"small val error: {total_error}")

    return relative_max, relative_mean, rmse


def compare_data_precision(dict_ref: dict, dict_cal: dict, device_type: str):
    keys_ref, keys_cal = set(dict_ref.keys()), set(dict_cal.keys())
    if not keys_ref.issubset(keys_cal):
        raise ValueError("The keys of dict_ref is not subset of dict_cal")

    for key in dict_ref.keys():
        val_a, val_b = dict_ref[key], dict_cal[key]
        if not isinstance(val_a, type(val_b)):
            raise ValueError("The data type of two dicts are different")

        if isinstance(val_a, torch.Tensor):
            validate_cmp(
                dtype=str(val_a.dtype).split(".")[-1],
                y_ref=val_a,
                y_cal=val_b,
                device_type=device_type,
            )
        else:
            raise ValueError("Non-tensor type is not currently supported")
