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
import hashlib
from dataclasses import dataclass

import torch

from test_add_rms_norm_precision_l1 import assert_commercial_l1

from add_rms_norm import add_rms_norm


SMALL_CENTERED_RANGES = ((-0.001, 0.001), (-0.001, 0.001), (0.5, 1.5))
UNIT_RANGES = ((-1.0, 1.0), (-1.0, 1.0), (0.5, 1.5))
LARGE_FINITE_RANGES = ((-8.0, 8.0), (-8.0, 8.0), (0.25, 2.0))
ZERO_RESIDUAL_RANGES = ((0.0, 0.0), (-0.0001, 0.0001), (0.75, 1.25))
CANCELLING_RANGES = ((-1.0, -1.0), (1.0, 1.0), (1.0, 1.0))


@dataclass(frozen=True)
class Case:
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    value_ranges: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
    epsilon: float = 1.0e-6


DOCUMENTED_GAMMA_H_CASES = (
    Case(
        "gamma_h_b1_s1_h3584_small_centered",
        (1, 1, 3584),
        torch.bfloat16,
        SMALL_CENTERED_RANGES,
    ),
    Case("gamma_h_b1_s1_h4096_unit", (1, 1, 4096), torch.bfloat16, UNIT_RANGES),
    Case(
        "gamma_h_b1_s1_h5120_large_finite",
        (1, 1, 5120),
        torch.bfloat16,
        LARGE_FINITE_RANGES,
    ),
    Case(
        "gamma_h_b1_s1_h8192_zero_residual",
        (1, 1, 8192),
        torch.bfloat16,
        ZERO_RESIDUAL_RANGES,
    ),
    Case(
        "gamma_h_b8_s1_h3584_cancelling",
        (8, 1, 3584),
        torch.bfloat16,
        CANCELLING_RANGES,
    ),
    Case(
        "gamma_h_b8_s1_h4096_small_centered",
        (8, 1, 4096),
        torch.bfloat16,
        SMALL_CENTERED_RANGES,
    ),
    Case("gamma_h_b8_s1_h5120_unit", (8, 1, 5120), torch.bfloat16, UNIT_RANGES),
    Case(
        "gamma_h_b8_s1_h8192_large_finite",
        (8, 1, 8192),
        torch.bfloat16,
        LARGE_FINITE_RANGES,
    ),
    Case(
        "gamma_h_b16_s1_h3584_zero_residual",
        (16, 1, 3584),
        torch.bfloat16,
        ZERO_RESIDUAL_RANGES,
    ),
    Case(
        "gamma_h_b16_s1_h4096_cancelling",
        (16, 1, 4096),
        torch.bfloat16,
        CANCELLING_RANGES,
    ),
    Case(
        "gamma_h_b16_s1_h5120_small_centered",
        (16, 1, 5120),
        torch.bfloat16,
        SMALL_CENTERED_RANGES,
    ),
    Case("gamma_h_b16_s1_h8192_unit", (16, 1, 8192), torch.bfloat16, UNIT_RANGES),
    Case(
        "gamma_h_b32_s1_h3584_large_finite",
        (32, 1, 3584),
        torch.bfloat16,
        LARGE_FINITE_RANGES,
    ),
    Case(
        "gamma_h_b32_s1_h4096_zero_residual",
        (32, 1, 4096),
        torch.bfloat16,
        ZERO_RESIDUAL_RANGES,
    ),
    Case(
        "gamma_h_b32_s1_h5120_cancelling",
        (32, 1, 5120),
        torch.bfloat16,
        CANCELLING_RANGES,
    ),
    Case(
        "gamma_h_b32_s1_h8192_small_centered",
        (32, 1, 8192),
        torch.bfloat16,
        SMALL_CENTERED_RANGES,
    ),
    Case("gamma_h_b64_s1_h3584_unit", (64, 1, 3584), torch.bfloat16, UNIT_RANGES),
    Case(
        "gamma_h_b64_s1_h4096_large_finite",
        (64, 1, 4096),
        torch.bfloat16,
        LARGE_FINITE_RANGES,
    ),
    Case(
        "gamma_h_b64_s1_h5120_zero_residual",
        (64, 1, 5120),
        torch.bfloat16,
        ZERO_RESIDUAL_RANGES,
    ),
    Case(
        "gamma_h_b64_s1_h8192_cancelling",
        (64, 1, 8192),
        torch.bfloat16,
        CANCELLING_RANGES,
    ),
)


CONTRACT_BOUNDARY_CASES = (
    Case("rank2_fp16_two_row", (32, 4096), torch.float16, UNIT_RANGES),
    Case("rank2_fp16_two_row_odd_tail", (33, 4096), torch.float16, UNIT_RANGES),
    Case("rank3_fp16_chunked", (2, 1, 12288), torch.float16, UNIT_RANGES),
)


def _require_npu() -> None:
    try:
        import torch_npu
    except ImportError as exc:
        raise RuntimeError(
            "test_add_rms_norm requires torch_npu and an available NPU"
        ) from exc
    if torch_npu.npu.device_count() < 1:
        raise RuntimeError("test_add_rms_norm requires at least one visible NPU")


def _seed(name: str) -> int:
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big") % (2**31)


def _uniform(shape, value_range, generator):
    low, high = value_range
    value = torch.rand(shape, dtype=torch.float64, generator=generator)
    return value * (high - low) + low


def _make_inputs(case: Case):
    generator = torch.Generator()
    generator.manual_seed(_seed(case.name))
    gamma_shape = (case.shape[-1],)

    x1_cpu = (
        _uniform(case.shape, case.value_ranges[0], generator)
        .to(case.dtype)
        .contiguous()
    )
    x2_cpu = (
        _uniform(case.shape, case.value_ranges[1], generator)
        .to(case.dtype)
        .contiguous()
    )
    gamma_cpu = (
        _uniform(gamma_shape, case.value_ranges[2], generator)
        .to(case.dtype)
        .contiguous()
    )
    npu_inputs = []
    for tensor in (x1_cpu, x2_cpu, gamma_cpu):
        npu_inputs.append(tensor.to(device="npu").contiguous())
    npu_inputs = tuple(npu_inputs)
    return (x1_cpu, x2_cpu, gamma_cpu), npu_inputs


def _reference(x1, x2, gamma, *, compute_dtype, output_dtype=None, epsilon=1.0e-6):
    z = x1.to(compute_dtype) + x2.to(compute_dtype)
    gamma_compute = gamma.to(compute_dtype)
    normalized_count = gamma.numel()
    normalized_vectors = z.reshape(-1, normalized_count)
    square_sum = torch.einsum("ij,ij->i", normalized_vectors, normalized_vectors)
    rstd_shape = tuple(z.shape[: z.dim() - gamma.dim()]) + (1,) * gamma.dim()
    variance = (square_sum / normalized_count).reshape(rstd_shape)
    rstd = torch.rsqrt(variance + float(epsilon))
    y = z * rstd * gamma_compute
    if output_dtype is None:
        return y, rstd, z
    return y.to(output_dtype), rstd.to(torch.float32), z.to(output_dtype)


def _assert_case(case: Case) -> None:
    _require_npu()
    cpu_inputs, npu_inputs = _make_inputs(case)
    actual = add_rms_norm(*npu_inputs, epsilon=case.epsilon)
    truth = _reference(*cpu_inputs, compute_dtype=torch.float64, epsilon=case.epsilon)
    cpu_baseline = _reference(
        *cpu_inputs,
        compute_dtype=torch.float32,
        output_dtype=case.dtype,
        epsilon=case.epsilon,
    )

    expected_rstd_shape = case.shape[:-1] + (1,)
    assert actual[0].shape == case.shape
    assert actual[0].dtype == case.dtype
    assert actual[1].shape == expected_rstd_shape
    assert actual[1].dtype == torch.float32
    assert actual[2].shape == case.shape
    assert actual[2].dtype == case.dtype
    assert_commercial_l1(
        actual,
        truth,
        cpu_baseline,
        case_id=case.name,
        dtype=(case.dtype, torch.float32, case.dtype),
        precision_level="L1",
    )
    print(f"PASS {case.name}: shape={case.shape}, gamma=[H], dtype={case.dtype}")


def _assert_full_rank_gamma_rejected() -> None:
    _require_npu()
    shape = (1, 1, 128)
    x1 = torch.zeros(shape, dtype=torch.bfloat16, device="npu")
    x2 = torch.zeros_like(x1)
    gamma = torch.ones_like(x1)
    try:
        add_rms_norm(x1, x2, gamma)
    except ValueError as exc:
        assert "gamma shape mismatch" in str(exc)
    else:
        raise AssertionError(
            "full-rank gamma must be rejected; this PR supports gamma=[H] only"
        )


def test_accuracy_add_rms_norm_documented_gamma_h_cases() -> None:
    assert len(DOCUMENTED_GAMMA_H_CASES) == 20
    for case in DOCUMENTED_GAMMA_H_CASES:
        _assert_case(case)


def test_accuracy_add_rms_norm_contract_boundaries() -> None:
    for case in CONTRACT_BOUNDARY_CASES:
        _assert_case(case)
    _assert_full_rank_gamma_rejected()


if __name__ == "__main__":
    test_accuracy_add_rms_norm_documented_gamma_h_cases()
    test_accuracy_add_rms_norm_contract_boundaries()
