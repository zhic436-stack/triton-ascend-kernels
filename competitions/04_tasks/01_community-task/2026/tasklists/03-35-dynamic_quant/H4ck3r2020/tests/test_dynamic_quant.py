# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import torch
import torch_npu

from test_dynamic_quant_precision_l1 import assert_commercial_l1

from dynamic_quant import dynamic_quant


@dataclass(frozen=True)
class Case:
    label: str
    shape: tuple[int, ...]
    dst_type: str
    value_range: tuple[float, float]
    dtype: torch.dtype = torch.bfloat16
    pattern: str = "uniform"


# Deterministic main-contract coverage. The labels describe tensor metadata and
# value families; the test does not read external task or benchmark files.
DOCUMENTED_MAIN_CASES = (
    Case(
        "bf16_int8_b1_s1_h3584_range_neg0p01_pos0p01",
        (1, 1, 3584),
        "int8",
        (-0.01, 0.01),
    ),
    Case("bf16_int8_b1_s1_h4096_range_neg1_pos1", (1, 1, 4096), "int8", (-1.0, 1.0)),
    Case("bf16_int8_b1_s1_h5120_range_neg8_pos8", (1, 1, 5120), "int8", (-8.0, 8.0)),
    Case(
        "bf16_int8_b1_s1_h8192_range_neg64_pos64", (1, 1, 8192), "int8", (-64.0, 64.0)
    ),
    Case(
        "bf16_int8_b8_s1_h3584_range_neg0p125_pos0p125",
        (8, 1, 3584),
        "int8",
        (-0.125, 0.125),
    ),
    Case("bf16_int8_b8_s1_h4096_range_neg2_pos2", (8, 1, 4096), "int8", (-2.0, 2.0)),
    Case(
        "bf16_int8_b8_s1_h5120_range_neg16_pos16", (8, 1, 5120), "int8", (-16.0, 16.0)
    ),
    Case(
        "bf16_int8_b8_s1_h8192_range_neg128_pos128",
        (8, 1, 8192),
        "int8",
        (-128.0, 128.0),
    ),
    Case("bf16_int8_b16_s1_h3584_zero", (16, 1, 3584), "int8", (0.0, 0.0)),
    Case("bf16_int8_b16_s1_h4096_range_neg4_pos4", (16, 1, 4096), "int8", (-4.0, 4.0)),
    Case(
        "bf16_int8_b16_s1_h5120_range_neg32_pos32", (16, 1, 5120), "int8", (-32.0, 32.0)
    ),
    Case(
        "bf16_int8_b16_s1_h8192_range_neg256_pos256",
        (16, 1, 8192),
        "int8",
        (-256.0, 256.0),
    ),
    Case(
        "bf16_int8_b32_s1_h3584_range_neg0p001_pos0p001",
        (32, 1, 3584),
        "int8",
        (-0.001, 0.001),
    ),
    Case("bf16_int8_b32_s1_h4096_range_neg8_pos2", (32, 1, 4096), "int8", (-8.0, 2.0)),
    Case(
        "bf16_int8_b32_s1_h5120_range_neg64_pos16", (32, 1, 5120), "int8", (-64.0, 16.0)
    ),
    Case(
        "bf16_int8_b32_s1_h8192_range_neg512_pos512",
        (32, 1, 8192),
        "int8",
        (-512.0, 512.0),
    ),
    Case(
        "bf16_int8_b64_s1_h3584_range_neg0p5_pos0p5", (64, 1, 3584), "int8", (-0.5, 0.5)
    ),
    Case(
        "bf16_int8_b64_s1_h4096_range_neg16_pos16", (64, 1, 4096), "int8", (-16.0, 16.0)
    ),
    Case(
        "bf16_int8_b64_s1_h5120_range_neg128_pos128",
        (64, 1, 5120),
        "int8",
        (-128.0, 128.0),
    ),
    Case(
        "bf16_int8_b64_s1_h8192_range_neg1024_pos1024",
        (64, 1, 8192),
        "int8",
        (-1024.0, 1024.0),
    ),
    Case(
        "bf16_int4_b1_s1_h3584_range_neg0p01_pos0p01",
        (1, 1, 3584),
        "int4",
        (-0.01, 0.01),
    ),
    Case("bf16_int4_b1_s1_h4096_range_neg1_pos1", (1, 1, 4096), "int4", (-1.0, 1.0)),
    Case("bf16_int4_b1_s1_h5120_range_neg8_pos8", (1, 1, 5120), "int4", (-8.0, 8.0)),
    Case(
        "bf16_int4_b1_s1_h8192_range_neg64_pos64", (1, 1, 8192), "int4", (-64.0, 64.0)
    ),
    Case(
        "bf16_int4_b8_s1_h3584_range_neg0p001_pos0p001",
        (8, 1, 3584),
        "int4",
        (-0.001, 0.001),
    ),
    Case("bf16_int4_b8_s1_h4096_range_neg2_pos2", (8, 1, 4096), "int4", (-2.0, 2.0)),
    Case("bf16_int4_b8_s1_h5120_range_neg16_pos4", (8, 1, 5120), "int4", (-16.0, 4.0)),
    Case(
        "bf16_int4_b8_s1_h8192_range_neg128_pos128",
        (8, 1, 8192),
        "int4",
        (-128.0, 128.0),
    ),
    Case("bf16_int4_b16_s1_h3584_zero", (16, 1, 3584), "int4", (0.0, 0.0)),
    Case("bf16_int4_b16_s1_h4096_range_neg4_pos4", (16, 1, 4096), "int4", (-4.0, 4.0)),
    Case(
        "bf16_int4_b16_s1_h5120_range_neg32_pos8", (16, 1, 5120), "int4", (-32.0, 8.0)
    ),
    Case(
        "bf16_int4_b16_s1_h8192_range_neg256_pos256",
        (16, 1, 8192),
        "int4",
        (-256.0, 256.0),
    ),
    Case(
        "bf16_int4_b32_s1_h3584_range_neg0p125_pos0p125",
        (32, 1, 3584),
        "int4",
        (-0.125, 0.125),
    ),
    Case("bf16_int4_b32_s1_h4096_range_neg8_pos8", (32, 1, 4096), "int4", (-8.0, 8.0)),
    Case(
        "bf16_int4_b32_s1_h5120_range_neg64_pos16", (32, 1, 5120), "int4", (-64.0, 16.0)
    ),
    Case(
        "bf16_int4_b32_s1_h8192_range_neg512_pos512",
        (32, 1, 8192),
        "int4",
        (-512.0, 512.0),
    ),
    Case(
        "bf16_int4_b64_s1_h3584_range_neg0p5_pos0p5", (64, 1, 3584), "int4", (-0.5, 0.5)
    ),
    Case(
        "bf16_int4_b64_s1_h4096_range_neg16_pos16", (64, 1, 4096), "int4", (-16.0, 16.0)
    ),
    Case(
        "bf16_int4_b64_s1_h5120_range_neg128_pos128",
        (64, 1, 5120),
        "int4",
        (-128.0, 128.0),
    ),
    Case(
        "bf16_int4_b64_s1_h8192_range_neg1024_pos1024",
        (64, 1, 8192),
        "int4",
        (-1024.0, 1024.0),
    ),
)


# Contract extensions and numerical boundaries that are intentionally separate
# from the public metadata mirror above.
CONTRACT_BOUNDARY_CASES = (
    Case("rank2_bf16_direct_rows4_h3072", (4, 3072), "int8", (-3.0, 3.0)),
    Case(
        "rank2_fp16_direct_rows8_h4096", (8, 4096), "int8", (-2.0, 2.0), torch.float16
    ),
    Case(
        "rank3_fp16_int4_rows8_h4096", (4, 2, 4096), "int4", (-4.0, 4.0), torch.float16
    ),
    Case("rank2_bf16_pair_owner_rows64_h4096", (64, 4096), "int8", (-0.5, 0.5)),
    Case(
        "rank3_fp16_keepdims_rows64_h5120",
        (8, 8, 5120),
        "int8",
        (-16.0, 16.0),
        torch.float16,
    ),
    Case(
        "rank3_bf16_large_hidden_divisible_h12288", (2, 1, 12288), "int8", (-32.0, 32.0)
    ),
    Case(
        "rank2_fp16_large_hidden_tail_h10000",
        (2, 10000),
        "int4",
        (-8.0, 8.0),
        torch.float16,
    ),
    Case(
        "rank3_bf16_single_h4096_min_subnormal",
        (1, 1, 4096),
        "int8",
        (0.0, 0.0),
        pattern="bf16_min_subnormal",
    ),
    Case(
        "rank3_bf16_single_h8192_min_subnormal",
        (1, 1, 8192),
        "int8",
        (0.0, 0.0),
        pattern="bf16_min_subnormal",
    ),
)


def _require_npu() -> None:
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        raise RuntimeError(
            "DynamicQuant self-check requires an available NPU; CPU fallback is not allowed"
        )
    if torch_npu is None:
        raise RuntimeError("DynamicQuant self-check requires torch_npu")


def _case_seed(label: str) -> int:
    digest = hashlib.sha256(label.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big") % (2**31)


def _make_cpu_input(case: Case) -> torch.Tensor:
    if case.pattern == "bf16_min_subnormal":
        values = torch.full(case.shape, 2.0**-133, dtype=torch.float32)
        values.reshape(-1)[1::2].neg_()
        return values.to(torch.bfloat16).contiguous()
    if case.pattern != "uniform":
        raise ValueError(f"unsupported input pattern {case.pattern!r}")

    low, high = case.value_range
    if low == high:
        values = torch.full(case.shape, float(low), dtype=torch.float64)
    else:
        generator = torch.Generator()
        generator.manual_seed(_case_seed(case.label))
        values = torch.rand(case.shape, dtype=torch.float64, generator=generator)
        values = values * (high - low) + low
    return values.to(case.dtype).contiguous()


def _quant_params(dst_type: str) -> tuple[int, int, int]:
    if dst_type == "int8":
        return -128, 127, 127
    if dst_type == "int4":
        return -8, 7, 7
    raise ValueError(f"unsupported dst_type {dst_type!r}")


def _reference_quantized(
    x: torch.Tensor, dst_type: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q_min, q_max, q_abs = _quant_params(dst_type)
    x64 = x.to(torch.float64)
    abs_max64 = torch.amax(torch.abs(x64), dim=-1, keepdim=True)
    scale_truth = abs_max64 / float(q_abs)
    safe_max64 = torch.where(abs_max64 == 0.0, torch.ones_like(abs_max64), abs_max64)
    ideal_q = x64 * (float(q_abs) / safe_max64)
    expected = torch.clamp(torch.round(ideal_q), q_min, q_max).to(torch.int8)

    x32 = x.to(torch.float32)
    abs_max32 = torch.amax(torch.abs(x32), dim=-1, keepdim=True)
    scale_cpu = abs_max32 / float(q_abs)
    return expected, scale_truth.squeeze(-1), scale_cpu.squeeze(-1)


def _assert_quantized_semantics(
    actual: torch.Tensor, expected: torch.Tensor, dst_type: str, label: str
) -> None:
    q_min, q_max, _ = _quant_params(dst_type)
    actual_cpu = actual.detach().cpu()
    assert actual_cpu.dtype == torch.int8
    assert int(actual_cpu.min().item()) >= q_min, f"{label}: output below {q_min}"
    assert int(actual_cpu.max().item()) <= q_max, f"{label}: output above {q_max}"
    difference = (actual_cpu.to(torch.int16) - expected.to(torch.int16)).abs()
    max_difference = int(difference.max().item())
    assert (
        max_difference <= 1
    ), f"{label}: quantized output differs by {max_difference}, expected at most one integer step"


def _assert_case(case: Case) -> None:
    _require_npu()
    x_cpu = _make_cpu_input(case)
    x = x_cpu.to(device="npu").contiguous()
    output, scale = dynamic_quant(x, case.dst_type)
    torch.npu.synchronize()
    expected, scale_truth, scale_cpu = _reference_quantized(x_cpu, case.dst_type)

    assert output.shape == x.shape
    assert scale.shape == x.shape[:-1]
    assert scale.dtype == torch.float32
    _assert_quantized_semantics(output, expected, case.dst_type, case.label)
    assert_commercial_l1(
        scale.detach().cpu(),
        scale_truth,
        scale_cpu,
        case_id=case.label,
        dtype="float32",
        precision_level="L1",
    )

    zero_rows = torch.amax(torch.abs(x_cpu.to(torch.float32)), dim=-1) == 0.0
    if torch.any(zero_rows).item():
        actual_scale = scale.detach().cpu()
        actual_output = output.detach().cpu()
        assert (
            torch.count_nonzero(actual_scale[zero_rows]).item() == 0
        ), f"{case.label}: zero row scale must be zero"
        assert (
            torch.count_nonzero(actual_output[zero_rows]).item() == 0
        ), f"{case.label}: zero row output must be zero"


def _run_cases(group: str, cases: tuple[Case, ...]) -> None:
    for index, case in enumerate(cases, start=1):
        print(f"[{group}] {index}/{len(cases)} {case.label}", flush=True)
        _assert_case(case)


def test_accuracy_dynamic_quant_current_public_metadata() -> None:
    assert len(DOCUMENTED_MAIN_CASES) == 40
    _run_cases("documented_main", DOCUMENTED_MAIN_CASES)


def test_accuracy_dynamic_quant_contract_boundaries() -> None:
    _run_cases("contract_boundary", CONTRACT_BOUNDARY_CASES)


def test_accuracy_dynamic_quant_int4_width_guard() -> None:
    _require_npu()
    x = torch.ones((2, 3, 10), dtype=torch.bfloat16, device="npu")
    try:
        dynamic_quant(x, "int4")
    except ValueError as error:
        assert "H divisible by 8" in str(error)
    else:
        raise AssertionError("logical INT4 must reject H that is not divisible by 8")


if __name__ == "__main__":
    test_accuracy_dynamic_quant_current_public_metadata()
    test_accuracy_dynamic_quant_contract_boundaries()
    test_accuracy_dynamic_quant_int4_width_guard()
    print(
        "DYNAMIC_QUANT_SELF_CHECK_PASS "
        f"main={len(DOCUMENTED_MAIN_CASES)} boundary={len(CONTRACT_BOUNDARY_CASES)}",
        flush=True,
    )
