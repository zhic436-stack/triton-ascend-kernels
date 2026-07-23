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

import ast
import hashlib
from dataclasses import dataclass
from pathlib import Path

import torch
import torch_npu

from test_kv_rms_norm_rope_cache_precision_l1 import assert_commercial_l1

from kv_rms_norm_rope_cache import kv_rms_norm_rope_cache


V1_DTYPES = (
    torch.bfloat16,
    torch.bfloat16,
    torch.bfloat16,
    torch.bfloat16,
    torch.int64,
    torch.bfloat16,
    torch.bfloat16,
)
DEFAULT_EPSILON = 1.0e-5

ZERO_UNIT_RANGES = (
    (0.0, 0.0),
    (1.0, 1.0),
    (-1.0, 1.0),
    (-1.0, 1.0),
    (0, 7),
    (0.0, 0.0),
    (0.0, 0.0),
)
SMALL_POSITIVE_RANGES = (
    (-0.01, 0.01),
    (0.75, 1.25),
    (-1.0, 1.0),
    (-1.0, 1.0),
    (0, 7),
    (-0.01, 0.01),
    (-0.01, 0.01),
)
UNIT_SIGNED_RANGES = (
    (-1.0, 1.0),
    (-1.0, 1.0),
    (-1.0, 1.0),
    (-1.0, 1.0),
    (0, 7),
    (-0.25, 0.25),
    (-0.25, 0.25),
)
LARGE_SIGNED_RANGES = (
    (-8.0, 8.0),
    (-2.0, 2.0),
    (-1.0, 1.0),
    (-1.0, 1.0),
    (0, 7),
    (-1.0, 1.0),
    (-1.0, 1.0),
)
EXTREME_SIGNED_RANGES = (
    (-64.0, 64.0),
    (-4.0, 4.0),
    (-1.0, 1.0),
    (-1.0, 1.0),
    (0, 7),
    (-8.0, 8.0),
    (-8.0, 8.0),
)
BOUNDARY_SENTINEL_INDEX_RANGES = (
    (-1.0, 1.0),
    (-1.0, 1.0),
    (-1.0, 1.0),
    (-1.0, 1.0),
    (-1, 7),
    (-0.25, 0.25),
    (-0.25, 0.25),
)


@dataclass(frozen=True)
class InputShapes:
    kv: tuple[int, ...]
    gamma: tuple[int, ...]
    cos: tuple[int, ...]
    sin: tuple[int, ...]
    index: tuple[int, ...]
    k_cache: tuple[int, ...]
    ckv_cache: tuple[int, ...]

    def __iter__(self):
        yield self.kv
        yield self.gamma
        yield self.cos
        yield self.sin
        yield self.index
        yield self.k_cache
        yield self.ckv_cache


@dataclass(frozen=True)
class CaseMetadata:
    label: str
    batch: int | str
    skv: int
    scache: int
    bcache_extra: int
    value_ranges: tuple[tuple[float, float], ...]
    index_pattern: str = "uniform_inclusive"
    dtypes: tuple[torch.dtype, ...] = V1_DTYPES
    epsilon: float = DEFAULT_EPSILON
    cache_mode: str = "Norm"

    def batch_size(self, vector_cores: int) -> int:
        if self.batch == "vector_cores_plus_one":
            return vector_cores + 1
        return int(self.batch)

    def input_shapes(self, vector_cores: int) -> InputShapes:
        bsz = self.batch_size(vector_cores)
        bcache = bsz + self.bcache_extra
        return InputShapes(
            kv=(bsz, 1, self.skv, 576),
            gamma=(512,),
            cos=(bsz, 1, 1, 64),
            sin=(bsz, 1, 1, 64),
            index=(bsz, self.skv),
            k_cache=(bcache, 1, self.scache, 64),
            ckv_cache=(bcache, 1, self.scache, 512),
        )


def _public_metadata(
    label: str,
    batch: int,
    value_ranges: tuple[tuple[float, float], ...],
) -> CaseMetadata:
    return CaseMetadata(
        label=label,
        batch=batch,
        skv=1,
        scache=8,
        bcache_extra=0,
        value_ranges=value_ranges,
    )


# Static, self-contained metadata for documented main-contract coverage. Labels
# describe semantics and do not copy external workload identifiers.
DOCUMENTED_MAIN_CASES = (
    _public_metadata("b1_zero_unit", 1, ZERO_UNIT_RANGES),
    _public_metadata("b1_small_positive", 1, SMALL_POSITIVE_RANGES),
    _public_metadata("b1_unit_signed", 1, UNIT_SIGNED_RANGES),
    _public_metadata("b1_large_signed", 1, LARGE_SIGNED_RANGES),
    _public_metadata("b8_extreme_signed", 8, EXTREME_SIGNED_RANGES),
    _public_metadata("b8_zero_unit", 8, ZERO_UNIT_RANGES),
    _public_metadata("b8_small_positive", 8, SMALL_POSITIVE_RANGES),
    _public_metadata("b8_unit_signed", 8, UNIT_SIGNED_RANGES),
    _public_metadata("b16_large_signed", 16, LARGE_SIGNED_RANGES),
    _public_metadata("b16_extreme_signed", 16, EXTREME_SIGNED_RANGES),
    _public_metadata("b16_zero_unit", 16, ZERO_UNIT_RANGES),
    _public_metadata("b16_small_positive", 16, SMALL_POSITIVE_RANGES),
    _public_metadata("b32_unit_signed", 32, UNIT_SIGNED_RANGES),
    _public_metadata("b32_large_signed", 32, LARGE_SIGNED_RANGES),
    _public_metadata("b32_extreme_signed", 32, EXTREME_SIGNED_RANGES),
    _public_metadata("b32_zero_unit", 32, ZERO_UNIT_RANGES),
    _public_metadata("b64_small_positive", 64, SMALL_POSITIVE_RANGES),
    _public_metadata("b64_unit_signed", 64, UNIT_SIGNED_RANGES),
    _public_metadata("b64_large_signed", 64, LARGE_SIGNED_RANGES),
    _public_metadata("b64_extreme_signed", 64, EXTREME_SIGNED_RANGES),
)

# These are contract boundaries absent from the current public metadata. The
# first combines the odd-tail/split-store, -1 sentinel, and Bcache>B checks;
# the second proves ordered multi-token duplicate-index last-write semantics.
CONTRACT_BOUNDARY_CASES = (
    CaseMetadata(
        label="vector_core_plus_one_odd_tail_sentinel",
        batch="vector_cores_plus_one",
        skv=1,
        scache=8,
        bcache_extra=2,
        value_ranges=BOUNDARY_SENTINEL_INDEX_RANGES,
        index_pattern="sentinel_mix",
    ),
    CaseMetadata(
        label="multi_token_duplicate_last_write",
        batch=3,
        skv=4,
        scache=8,
        bcache_extra=0,
        value_ranges=BOUNDARY_SENTINEL_INDEX_RANGES,
        index_pattern="duplicate_last_write",
    ),
)


def _require_npu() -> tuple[int, int]:
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        raise RuntimeError(
            "KvRmsNormRopeCache self-check requires an available NPU; CPU fallback is forbidden"
        )
    device_index = int(torch.npu.current_device())
    torch.empty((), device=f"npu:{device_index}")
    limits = torch_npu.npu.npu_config.get_device_limit(device_index)
    vector_cores = int(limits.get("vector_core_num", 0))
    if vector_cores <= 0:
        raise RuntimeError(
            f"invalid vector core count for npu:{device_index}: {limits}"
        )
    return device_index, vector_cores


def _case_seed(label: str) -> int:
    digest = hashlib.sha256(label.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big") % (2**31)


def _bf16_uniform(
    shape: tuple[int, ...],
    low: float,
    high: float,
    generator: torch.Generator,
) -> torch.Tensor:
    values = torch.rand(shape, dtype=torch.float64, generator=generator)
    return (values * (high - low) + low).to(torch.bfloat16)


def _make_cpu_inputs(
    metadata: CaseMetadata, vector_cores: int
) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator()
    generator.manual_seed(_case_seed(metadata.label))
    tensors: list[torch.Tensor] = []
    for shape, dtype, value_range in zip(
        metadata.input_shapes(vector_cores), metadata.dtypes, metadata.value_ranges
    ):
        low, high = value_range
        if dtype == torch.int64:
            tensor = torch.randint(
                int(low), int(high) + 1, shape, dtype=torch.int64, generator=generator
            )
        else:
            tensor = _bf16_uniform(shape, float(low), float(high), generator)
        tensors.append(tensor.contiguous())

    index = tensors[4]
    if metadata.index_pattern == "sentinel_mix":
        flat = index.reshape(-1)
        flat[1::4] = -1
        flat[3::4] = 0
    elif metadata.index_pattern == "duplicate_last_write":
        destinations = torch.arange(index.shape[0], dtype=torch.int64) % metadata.scache
        index[:, 0] = destinations
        index[:, 1] = destinations
        index[:, 2] = -1
        index[:, 3] = destinations
    elif metadata.index_pattern != "uniform_inclusive":
        raise ValueError(f"unknown index pattern: {metadata.index_pattern}")
    return tuple(tensors)


def _reference(
    inputs: tuple[torch.Tensor, ...],
    epsilon: float,
    compute_dtype: torch.dtype,
    output_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    kv, gamma, cos, sin, index, k_cache, ckv_cache = inputs
    value = kv[..., :512].to(compute_dtype)
    rope = kv[..., 512:].to(compute_dtype)
    rope_even = rope[..., 0::2]
    rope_odd = rope[..., 1::2]
    cos_value = cos.to(compute_dtype)
    sin_value = sin.to(compute_dtype)
    k_lo = rope_even * cos_value[..., :32] - rope_odd * sin_value[..., :32]
    k_hi = rope_odd * cos_value[..., 32:] + rope_even * sin_value[..., 32:]
    k_value = torch.cat((k_lo, k_hi), dim=-1)
    variance = torch.mean(value * value, dim=-1, keepdim=True)
    ckv_value = value * torch.rsqrt(variance + float(epsilon)) * gamma.to(compute_dtype)

    ref_k = k_cache.to(compute_dtype).clone()
    ref_ckv = ckv_cache.to(compute_dtype).clone()
    bsz, _, skv, _ = kv.shape
    scache = int(k_cache.shape[2])
    for b in range(int(bsz)):
        for s in range(int(skv)):
            destination = int(index[b, s])
            if 0 <= destination < scache:
                ref_k[b, 0, destination, :] = k_value[b, 0, s, :]
                ref_ckv[b, 0, destination, :] = ckv_value[b, 0, s, :]
    if output_dtype is not None:
        ref_k = ref_k.to(output_dtype)
        ref_ckv = ref_ckv.to(output_dtype)
    return ref_k, ref_ckv


def _dispatch_family(metadata: CaseMetadata, vector_cores: int) -> str:
    bsz = metadata.batch_size(vector_cores)
    rows_per_program = max(1, (bsz + vector_cores - 1) // vector_cores)
    if metadata.skv == 1 and rows_per_program == 1 and bsz > vector_cores // 2:
        rows_per_program = 2
    grid_size = (bsz + rows_per_program - 1) // rows_per_program
    has_tail = grid_size * rows_per_program != bsz
    uses_paired_rows = metadata.skv == 1 and rows_per_program == 2
    fills_high_grid = not has_tail and grid_size > vector_cores // 2
    if uses_paired_rows and fills_high_grid:
        return "high_grid_pair"
    if grid_size <= vector_cores // 2:
        return "generic_merged_store"
    return "generic_split_store"


def _assert_metadata(metadata: CaseMetadata, vector_cores: int) -> None:
    cpu_inputs = _make_cpu_inputs(metadata, vector_cores)
    npu_inputs = tuple(tensor.to(device="npu").contiguous() for tensor in cpu_inputs)
    kv, gamma, cos, sin, index, k_cache, ckv_cache = npu_inputs
    actual_k = k_cache.clone()
    actual_ckv = ckv_cache.clone()
    actual = kv_rms_norm_rope_cache(
        kv,
        gamma,
        cos,
        sin,
        index,
        actual_k,
        actual_ckv,
        metadata.epsilon,
        metadata.cache_mode,
    )
    assert actual[0] is actual_k and actual[1] is actual_ckv
    assert actual[0].data_ptr() == actual_k.data_ptr()
    assert actual[1].data_ptr() == actual_ckv.data_ptr()
    torch.npu.synchronize()

    truth = _reference(cpu_inputs, metadata.epsilon, torch.float64, None)
    cpu_baseline = _reference(
        cpu_inputs, metadata.epsilon, torch.float32, torch.bfloat16
    )
    assert_commercial_l1(
        actual,
        truth,
        cpu_baseline,
        case_id=metadata.label,
        dtype="bfloat16",
        precision_level="L1",
    )


def test_accuracy_current_public_v2_metadata() -> None:
    _, vector_cores = _require_npu()
    assert len(DOCUMENTED_MAIN_CASES) == 20
    families = set()
    for metadata in DOCUMENTED_MAIN_CASES:
        families.add(_dispatch_family(metadata, vector_cores))
    assert "generic_merged_store" in families
    assert "high_grid_pair" in families
    for metadata in DOCUMENTED_MAIN_CASES:
        _assert_metadata(metadata, vector_cores)


def test_accuracy_contract_boundary_metadata() -> None:
    _, vector_cores = _require_npu()
    assert _dispatch_family(CONTRACT_BOUNDARY_CASES[0], vector_cores) in {
        "generic_split_store",
        "high_grid_pair",
    }
    for metadata in CONTRACT_BOUNDARY_CASES:
        _assert_metadata(metadata, vector_cores)


def test_kernel_tail_index_is_nonnegative() -> None:
    kernel_path = Path(__file__).parents[1] / "kernel" / "kv_rms_norm_rope_cache.py"
    source = kernel_path.read_text(encoding="utf-8")

    assert "tl.maximum(bsz - 1, 0)" in source
    ast.parse(source)


if __name__ == "__main__":
    test_accuracy_current_public_v2_metadata()
    test_accuracy_contract_boundary_metadata()
