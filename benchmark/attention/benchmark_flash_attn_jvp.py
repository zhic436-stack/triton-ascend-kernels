# Copyright © 2026 Huawei Technologies Co., Ltd.
import pytest
import torch
import torch_npu  # noqa: F401

from triton_ascend_kernels.attention import flash_attn_jvp_fwd

from tests.attention.test_flash_attn_jvp import flash_attn_jvp_ref
from benchmark.utils import Benchmark, OpType


torch.use_deterministic_algorithms(True)

device = "npu"


def _make_case(b, h, sq, sv, dq, dv, dtype, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = (torch.randn(b, h, sq, dq, generator=g) * 0.5).to(dtype).to(device)
    k = (torch.randn(b, h, sv, dq, generator=g) * 0.5).to(dtype).to(device)
    v = (torch.randn(b, h, sv, dv, generator=g) * 0.5).to(dtype).to(device)
    tq = (torch.randn(b, h, sq, dq, generator=g) * 0.5).to(dtype).to(device)
    tk = (torch.randn(b, h, sv, dq, generator=g) * 0.5).to(dtype).to(device)
    tv = (torch.randn(b, h, sv, dv, generator=g) * 0.5).to(dtype).to(device)
    return q, k, v, tq, tk, tv


@pytest.mark.xdist_group("benchmark")
@pytest.mark.flaky(reruns=3, reruns_delay=2)
@pytest.mark.parametrize(
    "b, h, sq, sv, dq, dv, dtype",
    [
        (1, 32, 2048, 2048, 64, 64, torch.float16),  # prefill 短段
        (2, 16, 4096, 4096, 64, 64, torch.float16),  # prefill 长段
        (1, 8, 2048, 2048, 128, 128, torch.bfloat16),  # d128 head
        (1, 32, 1024, 8192, 64, 64, torch.float16),  # 长 KV（搬运倾斜）
    ],
)
def test_benchmark_flash_attn_jvp(b, h, sq, sv, dq, dv, dtype):
    q, k, v, tq, tk, tv = _make_case(b, h, sq, sv, dq, dv, dtype, 0)
    sm_scale = dq ** (-0.5)

    benchmark = Benchmark(
        triton_op=lambda: flash_attn_jvp_fwd(q, k, v, tq, tk, tv, sm_scale=sm_scale),
        torch_op=lambda: flash_attn_jvp_ref(q, k, v, tq, tk, tv, sm_scale),
        op_type=OpType.CV,
    )
    benchmark.run()
