# -*- coding: utf-8 -*-
# diffusion_attention 性能测试: Triton vs npu_fusion_attention

import logging
import os
import sys
from dataclasses import dataclass

import pysqlite3
import torch
import torch_npu
import triton

sys.modules["sqlite3"] = pysqlite3
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from test_common import create_attention_inputs, get_device
from src.diffusion_attention import (
    diffusion_attention_fwd as triton_diffusion_attention_fwd,
)

logging.basicConfig(level=logging.INFO)
DEVICE = get_device()


# ============================================================================
# npu_fusion_attention 提供者
# ============================================================================


def npu_fusion_attention_fwd(query, key, value, mask, scale, enable_gqa):
    """通过 torch_npu.npu_fusion_attention 调用 NPU 原生 Flash Attention。"""
    npu_mask = ~mask.to(torch.bool)  # True=屏蔽
    head_num = query.shape[1]
    result = torch_npu.npu_fusion_attention(
        query,
        key,
        value,
        head_num=head_num,
        input_layout="BNSD",
        scale=scale,
        atten_mask=npu_mask,
        sparse_mode=1,
    )
    return result[0], None  # attention_out, None (保持接口一致，返回 2 个值)


# ============================================================================
# 辅助函数
# ============================================================================

SIZE_TO_SHAPE = {
    16384: (1, 4, 64, 64),
    2097152: (4, 16, 512, 64),
    16777216: (4, 32, 1024, 128),
}

FULL_SIZES = [16384, 2097152, 16777216]


@dataclass
class AttentionInputs:
    """Attention 算子输入参数封装类"""

    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    mask: torch.Tensor
    scale: float
    enable_gqa: bool


def _build_args(B, N, S, H, device, enable_gqa=False) -> AttentionInputs:
    """构建 Attention 输入参数"""
    query, key, value, mask = create_attention_inputs(
        B, N, S, H, device, enable_gqa=enable_gqa, mask_type="full"
    )
    scale = 1.0 / (H**0.5)
    return AttentionInputs(query, key, value, mask, scale, enable_gqa)


def _bandwidth(ms, query, key, value, output):
    input_bytes = (query.numel() + key.numel() + value.numel()) * query.element_size()
    output_bytes = (
        output.numel() * output.element_size()
        + query.shape[0] * query.shape[1] * query.shape[2] * 4
    )
    total_bytes = input_bytes + output_bytes
    return total_bytes * 1e-9 / (ms * 1e-3)


def _run_benchmark(size, provider, enable_gqa=False, rep=100):
    B, N, S, H = SIZE_TO_SHAPE[size]
    inputs = _build_args(B, N, S, H, DEVICE, enable_gqa=enable_gqa)

    if provider == "triton":

        def fn():
            return triton_diffusion_attention_fwd(
                inputs.query,
                inputs.key,
                inputs.value,
                mask=inputs.mask,
                scale=inputs.scale,
                enable_gqa=inputs.enable_gqa,
            )

    elif provider == "npu":

        def fn():
            return npu_fusion_attention_fwd(
                inputs.query,
                inputs.key,
                inputs.value,
                inputs.mask,
                inputs.scale,
                inputs.enable_gqa,
            )

    else:
        raise ValueError(f"Unknown provider: {provider}")

    for _ in range(10):
        try:
            fn()
        except Exception as e:
            logging.error(f"Error in prewarm [{provider}]: {e}")
            return None, None

    try:
        ms = triton.testing.do_bench(fn, rep=rep, quantiles=None)
        output, _ = fn()  # 两个 provider 都返回 2 个值，取第一个作为 output
        gbps = _bandwidth(ms, inputs.query, inputs.key, inputs.value, output)
        return ms, gbps
    except Exception as e:
        logging.error(f"Error in benchmark [{provider}]: {e}")
        return None, None


# ============================================================================
# 非 GQA 场景: Triton vs NPU
# ============================================================================


def benchmark_non_gqa_time(size, provider):
    ms, _ = _run_benchmark(size, provider, enable_gqa=False)
    return ms if ms is not None else 0.0


def benchmark_non_gqa_bandwidth(size, provider):
    _, gbps = _run_benchmark(size, provider, enable_gqa=False)
    return gbps if gbps is not None else 0.0


_PROVIDERS = ["triton", "npu"]
_PROVIDER_NAMES = ["Triton", "NPU"]
_PROVIDER_STYLES = [("blue", "-"), ("green", "-")]


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["size"],
        x_vals=FULL_SIZES,
        x_log=True,
        line_arg="provider",
        line_vals=_PROVIDERS,
        line_names=_PROVIDER_NAMES,
        styles=_PROVIDER_STYLES,
        ylabel="ms",
        plot_name="non-gqa-time",
        args={},
    )
)
def benchmark_non_gqa_time_plot(size, provider):
    return benchmark_non_gqa_time(size, provider)


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["size"],
        x_vals=FULL_SIZES,
        x_log=True,
        line_arg="provider",
        line_vals=_PROVIDERS,
        line_names=_PROVIDER_NAMES,
        styles=_PROVIDER_STYLES,
        ylabel="GB/s",
        plot_name="non-gqa-bandwidth",
        args={},
    )
)
def benchmark_non_gqa_bandwidth_plot(size, provider):
    return benchmark_non_gqa_bandwidth(size, provider)


# ============================================================================
# GQA 场景: Triton vs NPU
# ============================================================================


def benchmark_gqa_time(size, provider):
    ms, _ = _run_benchmark(size, provider, enable_gqa=True)
    return ms if ms is not None else 0.0


def benchmark_gqa_bandwidth(size, provider):
    _, gbps = _run_benchmark(size, provider, enable_gqa=True)
    return gbps if gbps is not None else 0.0


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["size"],
        x_vals=FULL_SIZES,
        x_log=True,
        line_arg="provider",
        line_vals=_PROVIDERS,
        line_names=_PROVIDER_NAMES,
        styles=_PROVIDER_STYLES,
        ylabel="ms",
        plot_name="gqa-time",
        args={},
    )
)
def benchmark_gqa_time_plot(size, provider):
    return benchmark_gqa_time(size, provider)


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["size"],
        x_vals=FULL_SIZES,
        x_log=True,
        line_arg="provider",
        line_vals=_PROVIDERS,
        line_names=_PROVIDER_NAMES,
        styles=_PROVIDER_STYLES,
        ylabel="GB/s",
        plot_name="gqa-bandwidth",
        args={},
    )
)
def benchmark_gqa_bandwidth_plot(size, provider):
    return benchmark_gqa_bandwidth(size, provider)


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    logging.info("=" * 60)
    logging.info("Diffusion Attention: Triton vs NPU Benchmark")
    logging.info("=" * 60)
    logging.info(f"Device: {DEVICE}")

    os.makedirs("../perf_time/", exist_ok=True)
    os.makedirs("../perf_bandwidth/", exist_ok=True)

    benchmark_non_gqa_time_plot.run(
        print_data=True, show_plots=False, save_path="../perf_time/"
    )
    benchmark_non_gqa_bandwidth_plot.run(
        print_data=True, show_plots=False, save_path="../perf_bandwidth/"
    )

    benchmark_gqa_time_plot.run(
        print_data=True, show_plots=False, save_path="../perf_time/"
    )
    benchmark_gqa_bandwidth_plot.run(
        print_data=True, show_plots=False, save_path="../perf_bandwidth/"
    )
