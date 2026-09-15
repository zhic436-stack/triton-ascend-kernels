# Copyright © 2026 Huawei Technologies Co., Ltd.
import pytest
import torch
import torch_npu  # noqa: F401

from triton_ascend_kernels.attention import compressor

from tests.attention.test_compressor import compressor_ref_vec
from benchmark.utils import Benchmark, OpType


torch.use_deterministic_algorithms(True)

device = "npu"

H_DIM, D = 5120, 512


def _make_case(bsz, seq_len, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(bsz, seq_len, H_DIM, generator=g).to(torch.bfloat16).to(device)
    wkv = (torch.randn(D, H_DIM, generator=g) * 0.02).to(torch.bfloat16).to(device)
    wgate = (torch.randn(D, H_DIM, generator=g) * 0.02).to(torch.bfloat16).to(device)
    norm_w = (torch.rand(D, generator=g) * 0.5 + 0.5).to(torch.bfloat16).to(device)
    state_cache = (
        (torch.randn(bsz, 64, 2 * D, generator=g) * 0.02).to(torch.float32).to(device)
    )
    return x, wkv, wgate, norm_w, state_cache


@pytest.mark.xdist_group("benchmark")
@pytest.mark.flaky(reruns=3, reruns_delay=2)
@pytest.mark.parametrize(
    "bsz, seq_len, ratio, start_pos",
    [
        (1, 104, 2, None),  # prefill：短段
        (2, 512, 2, None),
        (4, 1024, 2, None),  # prefill：长段
        (1, 1, 2, 1023),  # decode：单流单 token，残余组从 cache 拼
        (8, 1, 2, 1023),
        (32, 1, 2, 1023),  # decode：批量化
    ],
)
def test_benchmark_compressor(bsz, seq_len, ratio, start_pos):
    x, wkv, wgate, norm_w, state_cache = _make_case(bsz, seq_len, 0)
    state_cache_t = state_cache.clone()

    benchmark = Benchmark(
        triton_op=lambda: compressor(
            x, wkv, wgate, state_cache, ratio, norm_w, start_pos=start_pos
        ),
        torch_op=lambda: compressor_ref_vec(
            x, wkv, wgate, state_cache_t, ratio, norm_w, start_pos=start_pos
        ),
        op_type=OpType.OTHER,
    )
    benchmark.run()
