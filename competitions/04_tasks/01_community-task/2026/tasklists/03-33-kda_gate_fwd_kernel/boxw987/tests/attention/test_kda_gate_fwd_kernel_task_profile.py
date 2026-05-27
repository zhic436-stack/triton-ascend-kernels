from __future__ import annotations

import os

import pytest
import torch

from triton_ascend_kernels.attention.kda_gate_fwd import kda_gate_fwd_kernel


def _require_npu() -> None:
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("NPU runtime is unavailable")


def _convert_tensor_with_device_type(indata: dict, device_type: str):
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


def _validate_close(reference: torch.Tensor, actual: torch.Tensor) -> None:
    dtype = str(reference.dtype).split(".")[-1]
    if dtype == "float16":
        torch.testing.assert_close(
            reference, actual, rtol=1e-3, atol=1e-3, equal_nan=True
        )
    elif dtype == "bfloat16":
        torch.testing.assert_close(
            reference.to(torch.float32),
            actual.to(torch.float32),
            rtol=5e-3,
            atol=5e-3,
            equal_nan=True,
        )
    elif dtype == "float32":
        torch.testing.assert_close(
            reference, actual, rtol=1e-5, atol=1e-5, equal_nan=True
        )
    else:
        assert torch.equal(actual, reference)


def _profiling_test(fn_triton, args=()) -> None:
    import torch_npu

    profile_dir = os.environ.get("KDA_TASK_PROFILE_DIR", "./result_dir")
    wait = 1
    warmup = 1
    active = 30
    repeat = 1
    skip_first = 1

    experimental_config = torch_npu.profiler._ExperimentalConfig(
        export_type=[torch_npu.profiler.ExportType.Text],
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        msprof_tx=False,
        aic_metrics=torch_npu.profiler.AiCMetrics.AiCoreNone,
        l2_cache=False,
        op_attr=False,
        data_simplification=False,
        record_op_args=False,
        gc_detect_threshold=None,
    )
    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.NPU],
        with_stack=False,
        record_shapes=False,
        profile_memory=False,
        with_flops=False,
        with_modules=False,
        schedule=torch_npu.profiler.schedule(
            wait=wait,
            warmup=warmup,
            active=active,
            repeat=repeat,
            skip_first=skip_first,
        ),
        experimental_config=experimental_config,
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(profile_dir),
    ) as prof:
        total_steps = repeat * (wait + warmup + active) + skip_first
        for _ in range(total_steps):
            fn_triton(*args)
            torch.npu.synchronize()
            prof.step()


def _load_task_case(ptfile_path: str):
    data = torch.load(ptfile_path, map_location=torch.device("cpu"), weights_only=True)
    input_data = _convert_tensor_with_device_type(data["input_data"], device_type="npu")
    return data, input_data


def _run_kernel(data: dict, input_data: dict) -> None:
    kda_gate_fwd_kernel[data["grid"]](**input_data)


@pytest.mark.functiontest
def test_kda_gate_fwd_kernel_task_asset_function(ptfile_path: str) -> None:
    _require_npu()

    data, input_data = _load_task_case(ptfile_path)
    _run_kernel(data, input_data)

    for key, reference in data["gpu_output"].items():
        _validate_close(reference, input_data[key].to("cpu"))


@pytest.mark.perftest
def test_kda_gate_fwd_kernel_task_asset_perf(ptfile_path: str) -> None:
    _require_npu()

    data, input_data = _load_task_case(ptfile_path)
    _profiling_test(_run_kernel, (data, input_data))
