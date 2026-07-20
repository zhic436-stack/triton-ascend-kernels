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

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch


PRECISION_LEVEL_THRESHOLDS = {
    "L0": {"mare": 10.0, "mere": 2.0, "rmse": 2.0},
    "L1": {"mare": 5.0, "mere": 1.5, "rmse": 1.5},
    "L2": {"mare": 2.0, "mere": 1.2, "rmse": 1.2},
}

RATIO_EPS = 1e-12


@dataclass(frozen=True)
class OutputPrecisionResult:
    index: int
    dtype: str
    passed: bool
    precision_decision: str
    mare: float
    mere: float
    rmse: float
    cpu_mare: float
    cpu_mere: float
    cpu_rmse: float
    mare_ratio: float
    mere_ratio: float
    rmse_ratio: float
    mare_threshold: float
    mere_threshold: float
    rmse_threshold: float
    max_diff: float
    mean_diff: float
    cpu_max_diff: float
    cpu_mean_diff: float
    total_count: int
    error_msg: str = ""


@dataclass(frozen=True)
class PrecisionL1Result:
    passed: bool
    case_id: str
    precision_level: str
    mare: float
    mere: float
    rmse: float
    cpu_mare: float
    cpu_mere: float
    cpu_rmse: float
    mare_ratio: float
    mere_ratio: float
    rmse_ratio: float
    mare_threshold: float
    mere_threshold: float
    rmse_threshold: float
    max_diff: float
    mean_diff: float
    cpu_max_diff: float
    cpu_mean_diff: float
    total_count: int
    precision_decision: str
    outputs: list[OutputPrecisionResult] = field(default_factory=list)

    def format_failure(self) -> str:
        if self.passed:
            return f"{self.case_id}: precision passed"
        lines = [
            (
                f"{self.case_id}: commercial double-baseline {self.precision_level} "
                f"failed, decision={self.precision_decision}, "
                f"MARE={self.mare:.6e}, CPU_MARE={self.cpu_mare:.6e}, "
                f"MARE_RATIO={self.mare_ratio:.6e}/{self.mare_threshold:.6e}, "
                f"MERE={self.mere:.6e}, CPU_MERE={self.cpu_mere:.6e}, "
                f"MERE_RATIO={self.mere_ratio:.6e}/{self.mere_threshold:.6e}, "
                f"RMSE={self.rmse:.6e}, CPU_RMSE={self.cpu_rmse:.6e}, "
                f"RMSE_RATIO={self.rmse_ratio:.6e}/{self.rmse_threshold:.6e}, "
                f"max_diff={self.max_diff:.6e}, cpu_max_diff={self.cpu_max_diff:.6e}, "
                f"total={self.total_count}"
            )
        ]
        for item in self.outputs:
            if item.passed:
                continue
            lines.append(
                (
                    f"  output[{item.index}] dtype={item.dtype}, "
                    f"decision={item.precision_decision}, "
                    f"MARE_RATIO={item.mare_ratio:.6e}/{item.mare_threshold:.6e} "
                    f"(actual={item.mare:.6e}, cpu={item.cpu_mare:.6e}), "
                    f"MERE_RATIO={item.mere_ratio:.6e}/{item.mere_threshold:.6e} "
                    f"(actual={item.mere:.6e}, cpu={item.cpu_mere:.6e}), "
                    f"RMSE_RATIO={item.rmse_ratio:.6e}/{item.rmse_threshold:.6e} "
                    f"(actual={item.rmse:.6e}, cpu={item.cpu_rmse:.6e}), "
                    f"max_diff={item.max_diff:.6e}, cpu_max_diff={item.cpu_max_diff:.6e}"
                )
            )
            if item.error_msg:
                lines.append(f"    {item.error_msg}")
        return "\n".join(lines)


def _dtype_name(dtype: torch.dtype | str) -> str:
    if isinstance(dtype, torch.dtype):
        return str(dtype).replace("torch.", "")
    return str(dtype).replace("torch.", "").lower()


def _precision_thresholds(level: str) -> dict[str, float]:
    level_key = str(level or "L1").upper()
    return dict(
        PRECISION_LEVEL_THRESHOLDS.get(level_key, PRECISION_LEVEL_THRESHOLDS["L1"])
    )


def _as_outputs(value: Any) -> list[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, (tuple, list)):
        result = list(value)
        if not all(isinstance(item, torch.Tensor) for item in result):
            raise TypeError("all outputs must be tensors")
        return result
    raise TypeError(
        f"expected Tensor or sequence of Tensor, got {type(value).__name__}"
    )


def _to_cpu(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.cpu() if tensor.device.type != "cpu" else tensor


def _safe_ratio(actual_metric: float, cpu_metric: float) -> float:
    if not math.isfinite(actual_metric) or not math.isfinite(cpu_metric):
        return float("inf")
    if abs(cpu_metric) <= RATIO_EPS:
        return 0.0 if abs(actual_metric) <= RATIO_EPS else float("inf")
    return actual_metric / cpu_metric


def _metric_pack(
    output: torch.Tensor, truth: torch.Tensor, valid_mask: torch.Tensor
) -> dict[str, float]:
    diff = torch.abs(output - truth)
    truth_abs = torch.abs(truth)
    rel = diff / (truth_abs + 1e-7)
    valid_diff = diff[valid_mask]
    valid_rel = rel[valid_mask]
    if valid_rel.numel() == 0:
        return {
            "mare": 0.0,
            "mere": 0.0,
            "rmse": 0.0,
            "max_diff": 0.0,
            "mean_diff": 0.0,
            "sum_squared_diff": 0.0,
        }
    return {
        "mare": float(valid_rel.max().item()),
        "mere": float(valid_rel.mean().item()),
        "rmse": math.sqrt(float(torch.mean(valid_diff * valid_diff).item())),
        "max_diff": float(valid_diff.max().item()),
        "mean_diff": float(valid_diff.mean().item()),
        "sum_squared_diff": float(torch.sum(valid_diff * valid_diff).item()),
    }


def _float32_within_one_ulp(
    actual: torch.Tensor,
    truth: torch.Tensor,
    valid_mask: torch.Tensor,
) -> bool:
    if actual.dtype != torch.float32:
        return False

    rounded_truth = truth.to(torch.float32)
    valid_rounded = rounded_truth[valid_mask]
    if not torch.all(torch.isfinite(valid_rounded)).item():
        return False

    negative_inf = torch.full_like(rounded_truth, -float("inf"))
    positive_inf = torch.full_like(rounded_truth, float("inf"))
    lower = torch.nextafter(rounded_truth, negative_inf)
    upper = torch.nextafter(rounded_truth, positive_inf)
    within_one_ulp = (actual == rounded_truth) | (actual == lower) | (actual == upper)
    return bool(torch.all(within_one_ulp[valid_mask]).item())


def _shape_error_result(
    index: int,
    dtype: str,
    thresholds: dict[str, float],
    actual_shape: torch.Size,
    truth_shape: torch.Size,
    label: str,
) -> OutputPrecisionResult:
    return OutputPrecisionResult(
        index=index,
        dtype=dtype,
        passed=False,
        precision_decision="shape_mismatch",
        mare=float("inf"),
        mere=float("inf"),
        rmse=float("inf"),
        cpu_mare=float("inf"),
        cpu_mere=float("inf"),
        cpu_rmse=float("inf"),
        mare_ratio=float("inf"),
        mere_ratio=float("inf"),
        rmse_ratio=float("inf"),
        mare_threshold=thresholds["mare"],
        mere_threshold=thresholds["mere"],
        rmse_threshold=thresholds["rmse"],
        max_diff=float("inf"),
        mean_diff=float("inf"),
        cpu_max_diff=float("inf"),
        cpu_mean_diff=float("inf"),
        total_count=0,
        error_msg=f"{label} shape mismatch: {tuple(actual_shape)} != truth {tuple(truth_shape)}",
    )


def _compare_one_output(
    index: int,
    actual: torch.Tensor,
    truth: torch.Tensor,
    cpu_baseline: torch.Tensor,
    *,
    dtype: str,
    precision_level: str,
) -> OutputPrecisionResult:
    thresholds = _precision_thresholds(precision_level)
    actual_raw = _to_cpu(actual)
    truth_raw = _to_cpu(truth)
    cpu_baseline_raw = _to_cpu(cpu_baseline)
    actual = actual_raw.double()
    truth = truth_raw.double()
    cpu_baseline = cpu_baseline_raw.double()

    if actual.shape != truth.shape:
        return _shape_error_result(
            index, dtype, thresholds, actual.shape, truth.shape, "actual"
        )
    if cpu_baseline.shape != truth.shape:
        return _shape_error_result(
            index, dtype, thresholds, cpu_baseline.shape, truth.shape, "cpu_baseline"
        )

    total_count = int(actual.numel())
    actual_nan = torch.isnan(actual)
    truth_nan = torch.isnan(truth)
    cpu_nan = torch.isnan(cpu_baseline)
    if (
        torch.any(actual_nan != truth_nan).item()
        or torch.any(cpu_nan != truth_nan).item()
    ):
        mismatch_count = int(
            ((actual_nan != truth_nan) | (cpu_nan != truth_nan)).sum().item()
        )
        return OutputPrecisionResult(
            index=index,
            dtype=dtype,
            passed=False,
            precision_decision="nan_mismatch",
            mare=float("inf"),
            mere=float("inf"),
            rmse=float("inf"),
            cpu_mare=float("inf"),
            cpu_mere=float("inf"),
            cpu_rmse=float("inf"),
            mare_ratio=float("inf"),
            mere_ratio=float("inf"),
            rmse_ratio=float("inf"),
            mare_threshold=thresholds["mare"],
            mere_threshold=thresholds["mere"],
            rmse_threshold=thresholds["rmse"],
            max_diff=float("inf"),
            mean_diff=float("inf"),
            cpu_max_diff=float("inf"),
            cpu_mean_diff=float("inf"),
            total_count=total_count,
            error_msg=f"NaN positions differ in {mismatch_count}/{total_count} elements",
        )

    actual_inf = torch.isinf(actual)
    truth_inf = torch.isinf(truth)
    cpu_inf = torch.isinf(cpu_baseline)
    actual_inf_match = (
        actual_inf & truth_inf & (torch.sign(actual) == torch.sign(truth))
    )
    cpu_inf_match = (
        cpu_inf & truth_inf & (torch.sign(cpu_baseline) == torch.sign(truth))
    )
    inf_mismatch = ((actual_inf | truth_inf) & ~actual_inf_match) | (
        (cpu_inf | truth_inf) & ~cpu_inf_match
    )
    if torch.any(inf_mismatch).item():
        mismatch_count = int(inf_mismatch.sum().item())
        return OutputPrecisionResult(
            index=index,
            dtype=dtype,
            passed=False,
            precision_decision="inf_mismatch",
            mare=float("inf"),
            mere=float("inf"),
            rmse=float("inf"),
            cpu_mare=float("inf"),
            cpu_mere=float("inf"),
            cpu_rmse=float("inf"),
            mare_ratio=float("inf"),
            mere_ratio=float("inf"),
            rmse_ratio=float("inf"),
            mare_threshold=thresholds["mare"],
            mere_threshold=thresholds["mere"],
            rmse_threshold=thresholds["rmse"],
            max_diff=float("inf"),
            mean_diff=float("inf"),
            cpu_max_diff=float("inf"),
            cpu_mean_diff=float("inf"),
            total_count=total_count,
            error_msg=f"Inf positions or signs differ in {mismatch_count}/{total_count} elements",
        )

    valid_mask = ~(torch.isnan(truth) | actual_inf_match | cpu_inf_match)
    actual_metrics = _metric_pack(actual, truth, valid_mask)
    cpu_metrics = _metric_pack(cpu_baseline, truth, valid_mask)

    mare_ratio = _safe_ratio(actual_metrics["mare"], cpu_metrics["mare"])
    mere_ratio = _safe_ratio(actual_metrics["mere"], cpu_metrics["mere"])
    rmse_ratio = _safe_ratio(actual_metrics["rmse"], cpu_metrics["rmse"])
    ratio_passed = (
        mare_ratio <= thresholds["mare"]
        and mere_ratio <= thresholds["mere"]
        and rmse_ratio <= thresholds["rmse"]
    )
    float32_one_ulp_passed = (
        not ratio_passed
        and dtype == "float32"
        and _float32_within_one_ulp(actual_raw, truth_raw, valid_mask)
    )
    passed = ratio_passed or float32_one_ulp_passed
    if ratio_passed:
        decision = "double_baseline_ratio_pass"
    elif float32_one_ulp_passed:
        decision = "float32_one_ulp_pass"
    elif rmse_ratio > thresholds["rmse"]:
        decision = "rmse_ratio_fail"
    elif mare_ratio > thresholds["mare"]:
        decision = "mare_ratio_fail"
    else:
        decision = "mere_ratio_fail"

    return OutputPrecisionResult(
        index=index,
        dtype=dtype,
        passed=passed,
        precision_decision=decision,
        mare=actual_metrics["mare"],
        mere=actual_metrics["mere"],
        rmse=actual_metrics["rmse"],
        cpu_mare=cpu_metrics["mare"],
        cpu_mere=cpu_metrics["mere"],
        cpu_rmse=cpu_metrics["rmse"],
        mare_ratio=mare_ratio,
        mere_ratio=mere_ratio,
        rmse_ratio=rmse_ratio,
        mare_threshold=thresholds["mare"],
        mere_threshold=thresholds["mere"],
        rmse_threshold=thresholds["rmse"],
        max_diff=actual_metrics["max_diff"],
        mean_diff=actual_metrics["mean_diff"],
        cpu_max_diff=cpu_metrics["max_diff"],
        cpu_mean_diff=cpu_metrics["mean_diff"],
        total_count=total_count,
    )


def compare_commercial_l1(
    actual_outputs: torch.Tensor | Sequence[torch.Tensor],
    truth_outputs: torch.Tensor | Sequence[torch.Tensor],
    cpu_baseline_outputs: torch.Tensor | Sequence[torch.Tensor],
    *,
    case_id: str = "<unnamed>",
    dtype: torch.dtype | str | Sequence[torch.dtype | str] = "float32",
    precision_level: str = "L1",
) -> PrecisionL1Result:
    actual_list = _as_outputs(actual_outputs)
    truth_list = _as_outputs(truth_outputs)
    cpu_list = _as_outputs(cpu_baseline_outputs)
    if not (len(actual_list) == len(truth_list) == len(cpu_list)):
        raise ValueError(
            "output count mismatch: "
            f"actual={len(actual_list)}, truth={len(truth_list)}, cpu_baseline={len(cpu_list)}"
        )

    if isinstance(dtype, (str, torch.dtype)):
        dtypes = [_dtype_name(dtype)] * len(actual_list)
    else:
        dtypes = [_dtype_name(item) for item in dtype]
        if len(dtypes) != len(actual_list):
            raise ValueError(
                f"dtype count mismatch: dtype={len(dtypes)}, outputs={len(actual_list)}"
            )

    output_results = []
    output_triples = zip(actual_list, truth_list, cpu_list)
    for i, (actual, truth, cpu_baseline) in enumerate(output_triples):
        output_results.append(
            _compare_one_output(
                i,
                actual,
                truth,
                cpu_baseline,
                dtype=dtypes[i],
                precision_level=precision_level,
            )
        )

    counted_results = [item for item in output_results if item.total_count > 0]
    total_count = sum(item.total_count for item in counted_results)
    if total_count:
        mere = (
            sum(item.mere * item.total_count for item in counted_results) / total_count
        )
        cpu_mere = (
            sum(item.cpu_mere * item.total_count for item in counted_results)
            / total_count
        )
        mean_diff = (
            sum(item.mean_diff * item.total_count for item in counted_results)
            / total_count
        )
        cpu_mean_diff = (
            sum(item.cpu_mean_diff * item.total_count for item in counted_results)
            / total_count
        )
    else:
        mere = 0.0
        cpu_mere = 0.0
        mean_diff = 0.0
        cpu_mean_diff = 0.0

    mare = max((item.mare for item in output_results), default=0.0)
    cpu_mare = max((item.cpu_mare for item in output_results), default=0.0)
    rmse = max((item.rmse for item in output_results), default=0.0)
    cpu_rmse = max((item.cpu_rmse for item in output_results), default=0.0)
    thresholds = _precision_thresholds(precision_level)
    failed_outputs = [item for item in output_results if not item.passed]
    has_float32_ulp_pass = False
    for item in output_results:
        if item.precision_decision == "float32_one_ulp_pass":
            has_float32_ulp_pass = True
            break
    if failed_outputs:
        decision = failed_outputs[0].precision_decision
    elif has_float32_ulp_pass:
        decision = "float32_one_ulp_pass"
    else:
        decision = (
            output_results[0].precision_decision if output_results else "not_evaluated"
        )

    return PrecisionL1Result(
        passed=all(item.passed for item in output_results),
        case_id=case_id,
        precision_level=precision_level,
        mare=mare,
        mere=mere,
        rmse=rmse,
        cpu_mare=cpu_mare,
        cpu_mere=cpu_mere,
        cpu_rmse=cpu_rmse,
        mare_ratio=_safe_ratio(mare, cpu_mare),
        mere_ratio=_safe_ratio(mere, cpu_mere),
        rmse_ratio=_safe_ratio(rmse, cpu_rmse),
        mare_threshold=thresholds["mare"],
        mere_threshold=thresholds["mere"],
        rmse_threshold=thresholds["rmse"],
        max_diff=max((item.max_diff for item in output_results), default=0.0),
        mean_diff=mean_diff,
        cpu_max_diff=max((item.cpu_max_diff for item in output_results), default=0.0),
        cpu_mean_diff=cpu_mean_diff,
        total_count=total_count,
        precision_decision=decision,
        outputs=output_results,
    )


def assert_commercial_l1(
    actual_outputs: torch.Tensor | Sequence[torch.Tensor],
    truth_outputs: torch.Tensor | Sequence[torch.Tensor],
    cpu_baseline_outputs: torch.Tensor | Sequence[torch.Tensor],
    *,
    case_id: str = "<unnamed>",
    dtype: torch.dtype | str | Sequence[torch.dtype | str] = "float32",
    precision_level: str = "L1",
) -> PrecisionL1Result:
    result = compare_commercial_l1(
        actual_outputs,
        truth_outputs,
        cpu_baseline_outputs,
        case_id=case_id,
        dtype=dtype,
        precision_level=precision_level,
    )
    assert result.passed, result.format_failure()
    return result


def test_shape_mismatch_aggregation_does_not_produce_nan() -> None:
    result = compare_commercial_l1(
        (torch.zeros(2), torch.zeros(3)),
        (torch.zeros(2), torch.zeros(4)),
        (torch.zeros(2), torch.zeros(4)),
        case_id="shape_mismatch_aggregation",
        dtype="float32",
    )

    assert not result.passed
    assert result.precision_decision == "shape_mismatch"
    assert result.total_count == 2
    assert result.mere == 0.0
    assert result.mean_diff == 0.0
    for value in (
        result.mare_ratio,
        result.mere_ratio,
        result.rmse_ratio,
        result.cpu_mere,
        result.cpu_mean_diff,
    ):
        assert not math.isnan(value)
    assert math.isinf(result.mare_ratio)
    assert result.mere_ratio == 0.0
    assert math.isinf(result.rmse_ratio)
