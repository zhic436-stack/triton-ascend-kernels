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
from typing import Sequence

import torch

from test_mrope_precision_l1 import assert_commercial_l1

from mrope import mrope


@dataclass(frozen=True)
class Case:
    case_id: str
    input_shape: list[list[int]]
    attrs: dict[str, object]
    value_range: list[list[float]]


def _case_seed(case_id: str) -> int:
    digest = hashlib.sha256(case_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big") % (2**31)


def _as_section(mrope_section) -> list[int]:
    if mrope_section is None:
        return [0, 0, 0]
    section = [int(v) for v in list(mrope_section)]
    return section or [0, 0, 0]


def _is_rope(section: Sequence[int]) -> bool:
    return not section or all(int(v) == 0 for v in section)


def _gen_bf16_uniform(
    shape: Sequence[int], value_range: Sequence[float], gen: torch.Generator
) -> torch.Tensor:
    low, high = float(value_range[0]), float(value_range[1])
    tensor = torch.rand(
        tuple(int(v) for v in shape), dtype=torch.float64, generator=gen
    )
    return (tensor * (high - low) + low).to(torch.bfloat16)


def _make_inputs(case: Case):
    gen = torch.Generator()
    gen.manual_seed(_case_seed(case.case_id))
    shapes = case.input_shape
    rotary_dim = int(shapes[3][1])
    half = rotary_dim // 2
    token_count = int(shapes[1][0])
    max_seq = int(shapes[3][0])

    if len(shapes[0]) == 1:
        positions_cpu = torch.arange(token_count, dtype=torch.int64) % max(1, max_seq)
    else:
        rows = int(shapes[0][0])
        base = torch.arange(token_count, dtype=torch.int64) % max(1, max_seq)
        positions_cpu = torch.stack(
            [(base + 7 * row) % max(1, max_seq) for row in range(rows)], dim=0
        )

    query_cpu = _gen_bf16_uniform(shapes[1], case.value_range[1], gen)
    key_cpu = _gen_bf16_uniform(shapes[2], case.value_range[2], gen)
    idx = torch.arange(max_seq, dtype=torch.float32).unsqueeze(1)
    freqs = torch.arange(half, dtype=torch.float32).unsqueeze(0)
    angles = idx / torch.pow(torch.tensor(10000.0), (2.0 * freqs) / max(1, rotary_dim))
    cos = torch.cos(angles)
    sin = torch.sin(angles)
    cache_cpu = torch.cat((cos, sin), dim=-1)

    cache_cpu = cache_cpu.to(torch.bfloat16)
    return {
        "cpu": (
            positions_cpu.contiguous(),
            query_cpu.contiguous(),
            key_cpu.contiguous(),
            cache_cpu.contiguous(),
        ),
        "npu": (
            positions_cpu.to(device="npu", dtype=torch.int64).contiguous(),
            query_cpu.to(device="npu").contiguous(),
            key_cpu.to(device="npu").contiguous(),
            cache_cpu.to(device="npu").contiguous(),
        ),
    }


def _decode_cache(
    cache: torch.Tensor, cache_mode: str, compute_dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    del cache_mode
    half = int(cache.shape[1]) // 2
    return cache[:, :half].to(compute_dtype), cache[:, half:].to(compute_dtype)


def _assemble_cos_sin(positions, cos_table, sin_table, section, cache_mode):
    if _is_rope(section):
        pos = positions.to(torch.long)
        return cos_table[pos], sin_table[pos]
    if str(cache_mode) == "interleave":
        if len(section) != 3:
            raise ValueError(
                "cache_mode='interleave' is supported only for 3-row MRoPE"
            )
        pos_rows = positions.to(torch.long)
        cos_rows = torch.stack([cos_table[pos_rows[row]] for row in range(3)], dim=0)
        sin_rows = torch.stack([sin_table[pos_rows[row]] for row in range(3)], dim=0)
        cos = cos_rows[0].clone()
        sin = sin_rows[0].clone()
        interleave_width = min(int(cos.shape[-1]), int(section[1]) * 3)
        if interleave_width > 1:
            cos[..., 1:interleave_width:3] = cos_rows[1, ..., 1:interleave_width:3]
            sin[..., 1:interleave_width:3] = sin_rows[1, ..., 1:interleave_width:3]
        if interleave_width > 2:
            cos[..., 2:interleave_width:3] = cos_rows[2, ..., 2:interleave_width:3]
            sin[..., 2:interleave_width:3] = sin_rows[2, ..., 2:interleave_width:3]
        return cos, sin
    cos_parts = []
    sin_parts = []
    start = 0
    for row, length in enumerate(section):
        end = start + int(length)
        pos = positions[row].to(torch.long)
        cos_parts.append(cos_table[pos, start:end])
        sin_parts.append(sin_table[pos, start:end])
        start = end
    return torch.cat(cos_parts, dim=-1), torch.cat(sin_parts, dim=-1)


def _apply_to_tensor(
    x, cos, sin, head_size, rotary_dim, rotary_mode, compute_dtype, output_dtype
):
    token_count = int(x.shape[0])
    heads = int(x.shape[1]) // int(head_size)
    out = x.to(compute_dtype).reshape(token_count, heads, int(head_size)).clone()
    rotary = out[:, :, :rotary_dim]
    half = rotary_dim // 2
    cos = cos[:, None, :]
    sin = sin[:, None, :]
    if str(rotary_mode) == "interleave":
        even = rotary[..., 0::2]
        odd = rotary[..., 1::2]
        rotated = torch.empty_like(rotary)
        rotated[..., 0::2] = even * cos - odd * sin
        rotated[..., 1::2] = odd * cos + even * sin
    else:
        first = rotary[..., :half]
        second = rotary[..., half:]
        rotated = torch.cat(
            (first * cos - second * sin, second * cos + first * sin), dim=-1
        )
    out[:, :, :rotary_dim] = rotated
    out = out.reshape_as(x)
    return out.to(dtype=output_dtype) if output_dtype is not None else out


def _reference(positions, query, key, cache, attrs, *, compute_dtype, output_dtype):
    section = _as_section(attrs.get("mrope_section"))
    head_size = int(attrs.get("head_size", 128))
    rotary_dim = int(cache.shape[1])
    if not _is_rope(section):
        assert sum(section) == rotary_dim // 2
    cos_table, sin_table = _decode_cache(
        cache, str(attrs.get("cache_mode", "default")), compute_dtype
    )
    cos, sin = _assemble_cos_sin(
        positions,
        cos_table,
        sin_table,
        section,
        str(attrs.get("cache_mode", "default")),
    )
    return (
        _apply_to_tensor(
            query,
            cos,
            sin,
            head_size,
            rotary_dim,
            str(attrs.get("rotary_mode", "half")),
            compute_dtype,
            output_dtype,
        ),
        _apply_to_tensor(
            key,
            cos,
            sin,
            head_size,
            rotary_dim,
            str(attrs.get("rotary_mode", "half")),
            compute_dtype,
            output_dtype,
        ),
    )


def _assert_case(case: Case):
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        raise RuntimeError(
            "MRoPE self-check requires an available NPU; CPU fallback is not allowed"
        )

    inputs = _make_inputs(case)
    positions_cpu, query_cpu, key_cpu, cache_cpu = inputs["cpu"]
    positions, query, key, cache = inputs["npu"]
    out = mrope(
        positions,
        query,
        key,
        cache,
        int(case.attrs.get("head_size", 128)),
        mrope_section=list(case.attrs.get("mrope_section") or [0, 0, 0]),
        rotary_mode=str(case.attrs.get("rotary_mode", "half")),
        cache_mode=str(case.attrs.get("cache_mode", "default")),
    )
    truth = _reference(
        positions_cpu,
        query_cpu,
        key_cpu,
        cache_cpu,
        case.attrs,
        compute_dtype=torch.float64,
        output_dtype=None,
    )
    cpu_baseline = _reference(
        positions_cpu,
        query_cpu,
        key_cpu,
        cache_cpu,
        case.attrs,
        compute_dtype=torch.float32,
        output_dtype=torch.bfloat16,
    )
    assert_commercial_l1(
        out, truth, cpu_baseline, case_id=case.case_id, dtype="bfloat16"
    )


def test_accuracy_mrope_public_template_subset():
    cases = [
        Case(
            "custom/mrope_1",
            [[1], [1, 3584], [1, 3584], [2048, 128]],
            {
                "head_size": 128,
                "mrope_section": [0, 0, 0],
                "rotary_mode": "half",
                "cache_mode": "default",
            },
            [[0, 2047], [-0.01, 0.01], [-0.01, 0.01], [-1.0, 1.0]],
        ),
        Case(
            "custom/mrope_2",
            [[3, 1], [1, 4096], [1, 4096], [2048, 128]],
            {
                "head_size": 128,
                "mrope_section": [16, 24, 24],
                "rotary_mode": "half",
                "cache_mode": "default",
            },
            [[0, 2047], [-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0]],
        ),
        Case(
            "custom/mrope_3",
            [[3, 1], [1, 5120], [1, 5120], [2048, 128]],
            {
                "head_size": 128,
                "mrope_section": [24, 20, 20],
                "rotary_mode": "interleave",
                "cache_mode": "default",
            },
            [[0, 2047], [-8.0, 8.0], [-8.0, 8.0], [-1.0, 1.0]],
        ),
        Case(
            "custom/mrope_4",
            [[4, 1], [1, 8192], [1, 8192], [2048, 128]],
            {
                "head_size": 128,
                "mrope_section": [16, 16, 16, 16],
                "rotary_mode": "half",
                "cache_mode": "default",
            },
            [[0, 2047], [-64.0, 16.0], [-16.0, 64.0], [-1.0, 1.0]],
        ),
        Case(
            "custom/mrope_5",
            [[3, 8], [8, 3584], [8, 3584], [2048, 64]],
            {
                "head_size": 128,
                "mrope_section": [8, 12, 12],
                "rotary_mode": "half",
                "cache_mode": "interleave",
            },
            [[0, 2047], [-256.0, 256.0], [-256.0, 256.0], [-1.0, 1.0]],
        ),
    ]
    for case in cases:
        _assert_case(case)


def test_accuracy_mrope_random_metadata_subset():
    cases = [
        Case(
            "custom/mrope_random_001",
            [[3, 16], [16, 4096], [16, 4096], [512, 128]],
            {
                "head_size": 128,
                "mrope_section": [16, 24, 24],
                "rotary_mode": "half",
                "cache_mode": "default",
            },
            [[0, 511], [-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0]],
        ),
        Case(
            "custom/mrope_random_002",
            [[3, 8], [8, 5120], [8, 5120], [512, 64]],
            {
                "head_size": 128,
                "mrope_section": [8, 12, 12],
                "rotary_mode": "half",
                "cache_mode": "interleave",
            },
            [[0, 511], [-128.0, 128.0], [-64.0, 64.0], [-1.0, 1.0]],
        ),
    ]
    for case in cases:
        _assert_case(case)


if __name__ == "__main__":
    test_accuracy_mrope_public_template_subset()
    test_accuracy_mrope_random_metadata_subset()
