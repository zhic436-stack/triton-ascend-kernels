# -*- coding: utf-8 -*-
# dequant_swiglu_quant 性能测试

import sys
import os
import logging
import torch
import torch_npu
import triton

logging.basicConfig(level=logging.INFO)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from test_common import (
    create_input_tensors,
    create_quant_scale,
    create_quant_offset,
    get_device,
)
from src.dequant_swiglu_quant import dequant_swiglu_quant as triton_dequant_swiglu_quant

DEVICE = get_device()


# ============================================================================
# 辅助函数：构建 benchmark 所需的输入和调用函数
# ============================================================================

# 数据量（输入 x 的元素数 = tokens_num * 2H）到 (tokens_num, hidden_size) 的映射
# x 形状为 [tokens_num, 2*hidden_size]，数据量 = tokens_num * 2 * hidden_size
# NPU限制：lastdimSize <= 10496，即 hidden_size <= 5248
SIZE_TO_SHAPE = {
    65536: (64, 512),  # 64 * 2 * 512
    262144: (128, 1024),  # 128 * 2 * 1024
    1048576: (512, 1024),  # 512 * 2 * 1024
    4194304: (1024, 2048),  # 1024 * 2 * 2048
    16777216: (2048, 4096),  # 2048 * 2 * 4096
    33554432: (4096, 4096),  # 4096 * 2 * 4096（修改：hidden_size=4096 < 5248，符合NPU限制）
}

# 各场景的数据量列表
FULL_SIZES = [65536, 262144, 1048576, 4194304, 16777216, 33554432]
PARTIAL_SIZES = [65536, 4194304, 33554432]  # 小/中/大
GROUP_SIZES = [4194304, 33554432]  # 中/大


def _build_args(tokens_num, hidden_size, dtype, quant_mode, group_num):
    """
    根据 dtype/quant_mode/group_num 构建输入参数。
    返回 (x, kwargs) 供 benchmark 使用。
    """
    x, weight_scale, activation_scale, bias = create_input_tensors(
        tokens_num, hidden_size, dtype, DEVICE
    )

    # 分组量化约束：group_index 存在时 bias 必须为 None
    has_group_index = group_num > 1 and quant_mode == 1
    if has_group_index:
        bias = None
        # 分组量化时，INT32 输入的 weight_scale 形状需要是 [group_num, x_hidden]
        # BF16 输入的 weight_scale 必须为 None（已在 create_input_tensors 中处理）
        if dtype == torch.int32:
            x_hidden = x.shape[-1]
            weight_scale = torch.randn(
                (group_num, x_hidden), dtype=torch.float32, device=DEVICE
            )

    has_quant_scale = True
    quant_scale = create_quant_scale(
        tokens_num, hidden_size, has_quant_scale, group_num=group_num, device=DEVICE
    )

    # 静态量化需要 quant_offset
    has_quant_offset = quant_mode == 0
    quant_offset = create_quant_offset(hidden_size, has_quant_offset, device=DEVICE)

    # 分组量化需要 group_index（仅动态量化支持）
    # group_index 形状为 [group_num]，每个元素表示该组的 token 数量
    if has_group_index:
        # 将 tokens_num 均匀分配到 group_num 组
        base_size = tokens_num // group_num
        remainder = tokens_num % group_num
        group_sizes = [
            base_size + (1 if i < remainder else 0) for i in range(group_num)
        ]
        group_index = torch.tensor(group_sizes, dtype=torch.int64, device=DEVICE)
    else:
        group_index = None

    kwargs = dict(
        weight_scale=weight_scale,
        activation_scale=activation_scale,
        bias=bias,
        quant_scale=quant_scale,
        quant_offset=quant_offset,
        group_index=group_index,
        quant_mode=quant_mode,
    )
    return x, kwargs


def _bandwidth(ms, x):
    """
    计算带宽，单位为 GB/s。
    考虑输入 x 的读取和输出（output + scale）的写入。
    """
    # 输入: x [TokensNum, 2H]
    input_bytes = x.numel() * x.element_size()
    # 输出: output [TokensNum, H] (int8=1byte) + scale [TokensNum] (float32=4bytes)
    output_bytes = (x.shape[0] * (x.shape[1] // 2)) * 1 + x.shape[0] * 4
    total_bytes = input_bytes + output_bytes
    return total_bytes * 1e-9 / (ms * 1e-3)


def _run_benchmark(size, dtype, quant_mode, group_num, provider, rep=100):
    """
    执行一次 benchmark，返回 (ms, bandwidth)。
    size: 输入数据量（x 的元素数）
    ms: 延迟（毫秒）
    bandwidth: 带宽（GB/s）
    """
    tokens_num, hidden_size = SIZE_TO_SHAPE[size]
    x, kwargs = _build_args(tokens_num, hidden_size, dtype, quant_mode, group_num)

    if provider == "triton":

        def fn():
            return triton_dequant_swiglu_quant(x, **kwargs)

    elif provider == "npu":

        def fn():
            return torch_npu.npu_dequant_swiglu_quant(x, **kwargs)

    else:
        raise ValueError(f"Unknown provider: {provider}")

    # 预热
    for _ in range(10):
        try:
            _ = fn()
        except Exception as e:
            logging.error(f"Error in prewarm: {e}")

    ms = triton.testing.do_bench(fn, rep=rep, quantiles=None)
    gbps = _bandwidth(ms, x)
    return ms, gbps


# ============================================================================
# INT32 输入 + 动态量化 + 单组
# ============================================================================


def benchmark_int32_dynamic(size, provider):
    return _run_benchmark(size, torch.int32, 1, 1, provider)


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["size"],
        x_vals=FULL_SIZES,
        x_log=True,
        line_arg="provider",
        line_vals=["triton", "npu"],
        line_names=["Triton", "NPU"],
        styles=[("blue", "-"), ("green", "-")],
        ylabel="ms",
        plot_name="int32-dynamic-time",
        args={},
    )
)
def benchmark_int32_dynamic_time(size, provider):
    ms, _ = benchmark_int32_dynamic(size, provider)
    return ms


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["size"],
        x_vals=FULL_SIZES,
        x_log=True,
        line_arg="provider",
        line_vals=["triton", "npu"],
        line_names=["Triton", "NPU"],
        styles=[("blue", "-"), ("green", "-")],
        ylabel="GB/s",
        plot_name="int32-dynamic-bandwidth",
        args={},
    )
)
def benchmark_int32_dynamic_bandwidth(size, provider):
    _, gbps = benchmark_int32_dynamic(size, provider)
    return gbps


# ============================================================================
# INT32 输入 + 静态量化 + 单组
# ============================================================================


def benchmark_int32_static(size, provider):
    return _run_benchmark(size, torch.int32, 0, 1, provider)


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["size"],
        x_vals=PARTIAL_SIZES,
        x_log=True,
        line_arg="provider",
        line_vals=["triton", "npu"],
        line_names=["Triton", "NPU"],
        styles=[("blue", "-"), ("green", "-")],
        ylabel="ms",
        plot_name="int32-static-time",
        args={},
    )
)
def benchmark_int32_static_time(size, provider):
    ms, _ = benchmark_int32_static(size, provider)
    return ms


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["size"],
        x_vals=PARTIAL_SIZES,
        x_log=True,
        line_arg="provider",
        line_vals=["triton", "npu"],
        line_names=["Triton", "NPU"],
        styles=[("blue", "-"), ("green", "-")],
        ylabel="GB/s",
        plot_name="int32-static-bandwidth",
        args={},
    )
)
def benchmark_int32_static_bandwidth(size, provider):
    _, gbps = benchmark_int32_static(size, provider)
    return gbps


# ============================================================================
# INT32 输入 + 分组量化（4组）
# ============================================================================


def benchmark_int32_group4(size, provider):
    return _run_benchmark(size, torch.int32, 1, 4, provider)


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["size"],
        x_vals=GROUP_SIZES,
        x_log=True,
        line_arg="provider",
        line_vals=["triton", "npu"],
        line_names=["Triton", "NPU"],
        styles=[("blue", "-"), ("green", "-")],
        ylabel="ms",
        plot_name="int32-group4-time",
        args={},
    )
)
def benchmark_int32_group4_time(size, provider):
    ms, _ = benchmark_int32_group4(size, provider)
    return ms


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["size"],
        x_vals=GROUP_SIZES,
        x_log=True,
        line_arg="provider",
        line_vals=["triton", "npu"],
        line_names=["Triton", "NPU"],
        styles=[("blue", "-"), ("green", "-")],
        ylabel="GB/s",
        plot_name="int32-group4-bandwidth",
        args={},
    )
)
def benchmark_int32_group4_bandwidth(size, provider):
    _, gbps = benchmark_int32_group4(size, provider)
    return gbps


# ============================================================================
# INT32 输入 + 分组量化（8组）
# ============================================================================


def benchmark_int32_group8(size, provider):
    return _run_benchmark(size, torch.int32, 1, 8, provider)


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["size"],
        x_vals=GROUP_SIZES,
        x_log=True,
        line_arg="provider",
        line_vals=["triton", "npu"],
        line_names=["Triton", "NPU"],
        styles=[("blue", "-"), ("green", "-")],
        ylabel="ms",
        plot_name="int32-group8-time",
        args={},
    )
)
def benchmark_int32_group8_time(size, provider):
    ms, _ = benchmark_int32_group8(size, provider)
    return ms


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["size"],
        x_vals=GROUP_SIZES,
        x_log=True,
        line_arg="provider",
        line_vals=["triton", "npu"],
        line_names=["Triton", "NPU"],
        styles=[("blue", "-"), ("green", "-")],
        ylabel="GB/s",
        plot_name="int32-group8-bandwidth",
        args={},
    )
)
def benchmark_int32_group8_bandwidth(size, provider):
    _, gbps = benchmark_int32_group8(size, provider)
    return gbps


# ============================================================================
# BF16 输入 + 动态量化 + 单组
# ============================================================================


def benchmark_bf16_dynamic(size, provider):
    return _run_benchmark(size, torch.bfloat16, 1, 1, provider)


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["size"],
        x_vals=FULL_SIZES,
        x_log=True,
        line_arg="provider",
        line_vals=["triton", "npu"],
        line_names=["Triton", "NPU"],
        styles=[("blue", "-"), ("green", "-")],
        ylabel="ms",
        plot_name="bf16-dynamic-time",
        args={},
    )
)
def benchmark_bf16_dynamic_time(size, provider):
    ms, _ = benchmark_bf16_dynamic(size, provider)
    return ms


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["size"],
        x_vals=FULL_SIZES,
        x_log=True,
        line_arg="provider",
        line_vals=["triton", "npu"],
        line_names=["Triton", "NPU"],
        styles=[("blue", "-"), ("green", "-")],
        ylabel="GB/s",
        plot_name="bf16-dynamic-bandwidth",
        args={},
    )
)
def benchmark_bf16_dynamic_bandwidth(size, provider):
    _, gbps = benchmark_bf16_dynamic(size, provider)
    return gbps


# ============================================================================
# BF16 输入 + 静态量化 + 单组
# ============================================================================


def benchmark_bf16_static(size, provider):
    return _run_benchmark(size, torch.bfloat16, 0, 1, provider)


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["size"],
        x_vals=PARTIAL_SIZES,
        x_log=True,
        line_arg="provider",
        line_vals=["triton", "npu"],
        line_names=["Triton", "NPU"],
        styles=[("blue", "-"), ("green", "-")],
        ylabel="ms",
        plot_name="bf16-static-time",
        args={},
    )
)
def benchmark_bf16_static_time(size, provider):
    ms, _ = benchmark_bf16_static(size, provider)
    return ms


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["size"],
        x_vals=PARTIAL_SIZES,
        x_log=True,
        line_arg="provider",
        line_vals=["triton", "npu"],
        line_names=["Triton", "NPU"],
        styles=[("blue", "-"), ("green", "-")],
        ylabel="GB/s",
        plot_name="bf16-static-bandwidth",
        args={},
    )
)
def benchmark_bf16_static_bandwidth(size, provider):
    _, gbps = benchmark_bf16_static(size, provider)
    return gbps


# ============================================================================
# BF16 输入 + 分组量化（4组）
# ============================================================================


def benchmark_bf16_group4(size, provider):
    return _run_benchmark(size, torch.bfloat16, 1, 4, provider)


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["size"],
        x_vals=GROUP_SIZES,
        x_log=True,
        line_arg="provider",
        line_vals=["triton", "npu"],
        line_names=["Triton", "NPU"],
        styles=[("blue", "-"), ("green", "-")],
        ylabel="ms",
        plot_name="bf16-group4-time",
        args={},
    )
)
def benchmark_bf16_group4_time(size, provider):
    ms, _ = benchmark_bf16_group4(size, provider)
    return ms


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["size"],
        x_vals=GROUP_SIZES,
        x_log=True,
        line_arg="provider",
        line_vals=["triton", "npu"],
        line_names=["Triton", "NPU"],
        styles=[("blue", "-"), ("green", "-")],
        ylabel="GB/s",
        plot_name="bf16-group4-bandwidth",
        args={},
    )
)
def benchmark_bf16_group4_bandwidth(size, provider):
    _, gbps = benchmark_bf16_group4(size, provider)
    return gbps


# ============================================================================
# BF16 输入 + 分组量化（8组）
# ============================================================================


def benchmark_bf16_group8(size, provider):
    return _run_benchmark(size, torch.bfloat16, 1, 8, provider)


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["size"],
        x_vals=GROUP_SIZES,
        x_log=True,
        line_arg="provider",
        line_vals=["triton", "npu"],
        line_names=["Triton", "NPU"],
        styles=[("blue", "-"), ("green", "-")],
        ylabel="ms",
        plot_name="bf16-group8-time",
        args={},
    )
)
def benchmark_bf16_group8_time(size, provider):
    ms, _ = benchmark_bf16_group8(size, provider)
    return ms


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["size"],
        x_vals=GROUP_SIZES,
        x_log=True,
        line_arg="provider",
        line_vals=["triton", "npu"],
        line_names=["Triton", "NPU"],
        styles=[("blue", "-"), ("green", "-")],
        ylabel="GB/s",
        plot_name="bf16-group8-bandwidth",
        args={},
    )
)
def benchmark_bf16_group8_bandwidth(size, provider):
    _, gbps = benchmark_bf16_group8(size, provider)
    return gbps


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    logging.info("=" * 60)
    logging.info("dequant_swiglu_quant Performance Benchmark")
    logging.info("=" * 60)
    logging.info(f"Device: {DEVICE}")

    # INT32 动态量化
    benchmark_int32_dynamic_time.run(
        print_data=True, show_plots=False, save_path="../perf_time/"
    )
    benchmark_int32_dynamic_bandwidth.run(
        print_data=True, show_plots=False, save_path="../perf_bandwidth/"
    )

    # INT32 静态量化
    benchmark_int32_static_time.run(
        print_data=True, show_plots=False, save_path="../perf_time/"
    )
    benchmark_int32_static_bandwidth.run(
        print_data=True, show_plots=False, save_path="../perf_bandwidth/"
    )

    # INT32 分组量化（4组）
    benchmark_int32_group4_time.run(
        print_data=True, show_plots=False, save_path="../perf_time/"
    )
    benchmark_int32_group4_bandwidth.run(
        print_data=True, show_plots=False, save_path="../perf_bandwidth/"
    )

    # INT32 分组量化（8组）
    benchmark_int32_group8_time.run(
        print_data=True, show_plots=False, save_path="../perf_time/"
    )
    benchmark_int32_group8_bandwidth.run(
        print_data=True, show_plots=False, save_path="../perf_bandwidth/"
    )

    # BF16 动态量化
    benchmark_bf16_dynamic_time.run(
        print_data=True, show_plots=False, save_path="../perf_time/"
    )
    benchmark_bf16_dynamic_bandwidth.run(
        print_data=True, show_plots=False, save_path="../perf_bandwidth/"
    )

    # BF16 静态量化
    benchmark_bf16_static_time.run(
        print_data=True, show_plots=False, save_path="../perf_time/"
    )
    benchmark_bf16_static_bandwidth.run(
        print_data=True, show_plots=False, save_path="../perf_bandwidth/"
    )

    # BF16 分组量化（4组）
    benchmark_bf16_group4_time.run(
        print_data=True, show_plots=False, save_path="../perf_time/"
    )
    benchmark_bf16_group4_bandwidth.run(
        print_data=True, show_plots=False, save_path="../perf_bandwidth/"
    )

    # BF16 分组量化（8组）
    benchmark_bf16_group8_time.run(
        print_data=True, show_plots=False, save_path="../perf_time/"
    )
    benchmark_bf16_group8_bandwidth.run(
        print_data=True, show_plots=False, save_path="../perf_bandwidth/"
    )
