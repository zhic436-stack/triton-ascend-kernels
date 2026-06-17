import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import torch
import torch_npu

sys.path.append(str(Path(__file__).resolve().parent.parent))
from kernel.moe_gating_topk_fused import (
    moe_gating_top_k_reference,
    moe_gating_top_k_triton,
)

MAX_EXPERTS_LIMIT = 2048


@dataclass
class TestCase:
    case_id: int
    category: str
    num_tokens: int
    num_experts: int
    group_count: int
    k_group: int
    k: int
    group_select_mode: int
    norm_type: int
    renorm: int
    out_flag: bool
    has_bias: bool
    dtype: torch.dtype


def is_power_of_two(v: int) -> bool:
    return v > 0 and (v & (v - 1)) == 0


def align32(v: int) -> int:
    return ((v + 31) // 32) * 32


def random_dtype() -> torch.dtype:
    return random.choice([torch.float16, torch.bfloat16, torch.float32])


def random_bool() -> bool:
    return bool(random.getrandbits(1))


def random_valid_group_count(num_experts: int) -> int:
    divisors = [d for d in range(1, min(num_experts, 64) + 1) if num_experts % d == 0]
    random.shuffle(divisors)
    for g in divisors:
        epg = num_experts // g
        if align32(epg) * g <= 2048:
            return g
    return 1


def make_normal_case(case_id: int) -> TestCase:
    num_experts = random.choice([32, 64, 128, 256, 512, 1024, 2048])
    group_select_mode = random.choice([0, 1])
    group_count = random_valid_group_count(num_experts)
    epg = num_experts // group_count
    if epg <= group_select_mode:
        group_count = 1
        epg = num_experts
    k_group = random.randint(1, group_count)
    k = random.randint(1, k_group * epg)
    return TestCase(
        case_id=case_id,
        category="normal",
        num_tokens=random.randint(1, 128),
        num_experts=num_experts,
        group_count=group_count,
        k_group=k_group,
        k=k,
        group_select_mode=group_select_mode,
        norm_type=random.choice([0, 1]),
        renorm=0,
        out_flag=random_bool(),
        has_bias=random_bool(),
        dtype=random_dtype(),
    )


def make_core_dim_overflow(case_id: int) -> TestCase:
    num_experts = random.randint(65536, 100000)
    return TestCase(
        case_id=case_id,
        category="coreDim>65535",
        num_tokens=random.randint(1, 128),
        num_experts=num_experts,
        group_count=1,
        k_group=1,
        k=1,
        group_select_mode=random.choice([0, 1]),
        norm_type=random.choice([0, 1]),
        renorm=0,
        out_flag=True,
        has_bias=random_bool(),
        dtype=random_dtype(),
    )


def make_non_power_two(case_id: int) -> TestCase:
    num_experts = random.choice(
        [3, 5, 6, 7, 9, 10, 12, 24, 48, 96, 250, 500, 999, 1500, 2034]
    )
    group_select_mode = random.choice([0, 1])
    group_count = random_valid_group_count(num_experts)
    epg = num_experts // group_count
    if epg <= group_select_mode:
        group_count = 1
        epg = num_experts
    k_group = random.randint(1, group_count)
    k = random.randint(1, k_group * epg)
    return TestCase(
        case_id=case_id,
        category="shape[-1]非2的整数幂",
        num_tokens=random.randint(1, 128),
        num_experts=num_experts,
        group_count=group_count,
        k_group=k_group,
        k=k,
        group_select_mode=group_select_mode,
        norm_type=random.choice([0, 1]),
        renorm=0,
        out_flag=True,
        has_bias=random_bool(),
        dtype=random_dtype(),
    )


def make_constraint_case(case_id: int) -> TestCase:
    sub = random.choice(
        [
            "group_count_not_divide",
            "k_group_out_of_range",
            "k_out_of_range",
            "group_mode_violation",
            "align32_violation",
            "renorm_violation",
            "norm_type_violation",
        ]
    )
    dt = random_dtype()

    if sub == "group_count_not_divide":
        return TestCase(
            case_id,
            "constraint/group_count_not_divide",
            32,
            256,
            7,
            1,
            1,
            0,
            0,
            0,
            True,
            True,
            dt,
        )
    if sub == "k_group_out_of_range":
        return TestCase(
            case_id,
            "constraint/k_group_out_of_range",
            32,
            256,
            8,
            9,
            1,
            0,
            0,
            0,
            True,
            True,
            dt,
        )
    if sub == "k_out_of_range":
        return TestCase(
            case_id,
            "constraint/k_out_of_range",
            32,
            256,
            8,
            2,
            1000,
            0,
            0,
            0,
            True,
            True,
            dt,
        )
    if sub == "group_mode_violation":
        # experts_per_group = 1, group_select_mode = 1 -> invalid
        return TestCase(
            case_id,
            "constraint/group_mode_violation",
            16,
            64,
            64,
            1,
            1,
            1,
            0,
            0,
            True,
            False,
            dt,
        )
    if sub == "align32_violation":
        # epg=33, align32=64, 64*33=2112 > MAX_EXPERTS_LIMIT
        return TestCase(
            case_id,
            "constraint/align32_violation",
            16,
            1089,
            33,
            1,
            1,
            0,
            0,
            0,
            True,
            False,
            dt,
        )
    if sub == "renorm_violation":
        return TestCase(
            case_id,
            "constraint/renorm_violation",
            32,
            256,
            8,
            1,
            1,
            0,
            0,
            1,
            True,
            True,
            dt,
        )
    return TestCase(
        case_id,
        "constraint/norm_type_violation",
        32,
        256,
        8,
        1,
        1,
        0,
        2,
        0,
        True,
        True,
        dt,
    )


def build_150_cases(seed: int = 20260506) -> List[TestCase]:
    random.seed(seed)
    cases: List[TestCase] = []
    cid = 1

    for _ in range(80):
        cases.append(make_normal_case(cid))
        cid += 1
    for _ in range(20):
        cases.append(make_core_dim_overflow(cid))
        cid += 1
    for _ in range(20):
        cases.append(make_non_power_two(cid))
        cid += 1
    for _ in range(30):
        cases.append(make_constraint_case(cid))
        cid += 1

    random.shuffle(cases)
    return cases


def expect_valid(c: TestCase) -> bool:
    """
    Validate that a generated test case satisfies all moe_gating_top_k input
    constraints, mirroring the runtime checks inside ``moe_gating_top_k_triton``.

    Returns True only when every constraint below holds; False otherwise.
    """
    if c.num_experts <= 0 or c.num_experts > MAX_EXPERTS_LIMIT:
        return False
    if c.group_count <= 0 or c.num_experts % c.group_count != 0:
        return False
    if c.group_select_mode not in (0, 1):
        return False
    if c.norm_type not in (0, 1):
        return False
    if c.renorm not in (0, 1):
        return False
    if not isinstance(c.out_flag, bool):
        return False
    epg = c.num_experts // c.group_count
    if c.group_select_mode == 1 and epg < 2:
        return False
    if align32(epg) * c.group_count > MAX_EXPERTS_LIMIT:
        return False
    if not (1 <= c.k_group <= c.group_count):
        return False
    if not (1 <= c.k <= c.k_group * epg):
        return False
    return True


def _canonical_metrics(
    idx_a: torch.Tensor,
    y_a: torch.Tensor,
    n_a: torch.Tensor | None,
    idx_b: torch.Tensor,
    y_b: torch.Tensor,
    n_b: torch.Tensor | None,
) -> dict:
    """
    Compare the expert-index output, activation weight ``y`` and (optional)
    full-row ``n`` produced by two ``moe_gating_top_k`` implementations.

    Because the operator is invariant to the order of the selected top-k
    experts along the last axis, the comparison first sorts both index tensors
    stably by expert id, then re-gathers ``y`` (or, when ``n`` is available,
    re-gathers from the full-row probability matrix) along that order before
    computing absolute differences.

    Args:
        idx_a: ``[M, k]`` int32 expert indices from implementation A.
        y_a:   ``[M, k]`` activation weights from implementation A.
        n_a:   ``[M, E]`` full-row normalized scores from A, or None.
        idx_b: ``[M, k]`` int32 expert indices from implementation B.
        y_b:   ``[M, k]`` activation weights from implementation B.
        n_b:   ``[M, E]`` full-row normalized scores from B, or None.

    Returns:
        A dict with:
            - ``idx_equal`` (bool): whether the raw index tensors match exactly.
            - ``idx_set_equal`` (bool): whether the sorted index sets match.
            - ``y_max_abs_diff`` (float): max abs error on the order-invariant y.
            - ``norm_max_abs_diff`` (float): max abs error on full-row scores.
            - ``y_tol`` / ``norm_tol``: tolerance thresholds used downstream.
            - ``precision_ok`` (bool): True iff ``idx_equal`` and both diffs are
              within their respective tolerances.
    """
    idx_equal = torch.equal(idx_a, idx_b)
    ord_a = torch.argsort(idx_a.to(torch.int64), dim=-1, stable=True)
    ord_b = torch.argsort(idx_b.to(torch.int64), dim=-1, stable=True)
    idx_a_sorted = idx_a.gather(1, ord_a)
    idx_b_sorted = idx_b.gather(1, ord_b)

    if n_a is not None and n_b is not None:
        y_a_sorted = n_a.gather(1, idx_a_sorted.to(torch.int64))
        y_b_sorted = n_b.gather(1, idx_b_sorted.to(torch.int64))
    else:
        y_a_sorted = y_a.gather(1, ord_a)
        y_b_sorted = y_b.gather(1, ord_b)

    y_diff = (y_a_sorted.float() - y_b_sorted.float()).abs().max().item()
    n_diff = (
        (n_a - n_b).abs().max().item() if (n_a is not None and n_b is not None) else 0.0
    )
    idx_set_equal = torch.equal(
        idx_a_sorted.to(torch.int64), idx_b_sorted.to(torch.int64)
    )
    y_tol = 1e-3
    n_tol = 1e-3

    return {
        "idx_equal": idx_equal,
        "idx_set_equal": idx_set_equal,
        "y_max_abs_diff": y_diff,
        "norm_max_abs_diff": n_diff,
        "y_tol": y_tol,
        "norm_tol": n_tol,
        "precision_ok": idx_equal and y_diff <= y_tol and n_diff <= n_tol,
    }


def run_case(c: TestCase) -> Tuple[bool, dict, str]:
    x = torch.randn(c.num_tokens, c.num_experts, device="npu", dtype=c.dtype)
    bias = (
        torch.randn(c.num_experts, device="npu", dtype=torch.float32)
        if c.has_bias
        else None
    )

    torch.npu.synchronize()
    t0 = time.perf_counter()
    y_t, idx_t, n_t = moe_gating_top_k_triton(
        x=x,
        bias_optional=bias,
        k=c.k,
        k_group=c.k_group,
        group_count=c.group_count,
        routed_scaling_factor=1.0,
        eps=1e-20,
        group_select_mode=c.group_select_mode,
        renorm=bool(c.renorm),
        norm_type=c.norm_type,
        out_flag=True,
    )
    torch.npu.synchronize()
    triton_ms = (time.perf_counter() - t0) * 1000.0

    torch.npu.synchronize()
    t1 = time.perf_counter()
    y_r, idx_r, n_r = moe_gating_top_k_reference(
        x=x,
        bias_optional=bias,
        k=c.k,
        k_group=c.k_group,
        group_count=c.group_count,
        routed_scaling_factor=1.0,
        eps=1e-20,
        group_select_mode=c.group_select_mode,
        renorm=bool(c.renorm),
        norm_type=c.norm_type,
        out_flag=True,
    )
    torch.npu.synchronize()
    ref_ms = (time.perf_counter() - t1) * 1000.0

    torch.npu.synchronize()
    t2 = time.perf_counter()
    y_n, idx_n, n_n = torch_npu.npu_moe_gating_top_k(
        x,
        c.k,
        bias=(bias.to(dtype=x.dtype).contiguous() if bias is not None else None),
        k_group=c.k_group,
        group_count=c.group_count,
        group_select_mode=c.group_select_mode,
        renorm=0,
        norm_type=c.norm_type,
        out_flag=True,
        routed_scaling_factor=1.0,
        eps=1e-20,
    )
    torch.npu.synchronize()
    npu_ms = (time.perf_counter() - t2) * 1000.0

    triton_vs_ref = _canonical_metrics(idx_t, y_t, n_t, idx_r, y_r, n_r)
    triton_vs_npu = _canonical_metrics(idx_t, y_t, n_t, idx_n, y_n, n_n)

    metrics = {
        "triton_ms": triton_ms,
        "reference_ms": ref_ms,
        "npu_ms": npu_ms,
        "triton_vs_reference": triton_vs_ref,
        "triton_vs_npu": triton_vs_npu,
    }
    precision_ok = triton_vs_ref["precision_ok"] and triton_vs_npu["precision_ok"]
    return precision_ok, metrics, "ok"


def main() -> None:
    if not hasattr(torch, "npu"):
        raise RuntimeError("需要 torch_npu 环境")

    overall_t0 = time.perf_counter()
    torch.manual_seed(20260506)
    cases = build_150_cases()
    if len(cases) != 150:
        raise RuntimeError(f"样例数量错误，期望 150，实际 {len(cases)}")

    passed, failed = [], []
    precision_mismatches = []

    for c in cases:
        expected = expect_valid(c)
        runtime_ok = False
        precision_ok = False
        msg = ""
        metrics = {}

        try:
            precision_ok, metrics, msg = run_case(c)
            runtime_ok = True
        except Exception as e:
            runtime_ok = False
            msg = f"{type(e).__name__}: {e}"

        # 合法样例必须运行成功且精度达标；非法样例必须被拒绝
        ok = (expected and runtime_ok and precision_ok) or (
            (not expected) and (not runtime_ok)
        )

        row = {
            "case_id": c.case_id,
            "category": c.category,
            "num_tokens": c.num_tokens,
            "num_experts": c.num_experts,
            "group_count": c.group_count,
            "k_group": c.k_group,
            "k": c.k,
            "group_select_mode": c.group_select_mode,
            "norm_type": c.norm_type,
            "renorm": c.renorm,
            "out_flag": c.out_flag,
            "dtype": str(c.dtype),
            "expected_valid": expected,
            "runtime_ok": runtime_ok,
            "precision_ok": precision_ok,
            "runtime_msg": msg,
            "metrics": metrics,
            "passed": ok,
        }

        if ok:
            passed.append(row)
        else:
            failed.append(row)

        if expected and runtime_ok and (not precision_ok):
            precision_mismatches.append(row)

    print(f"总样例数: {len(cases)}")
    print(f"通过数量: {len(passed)}")
    print(f"未通过数量: {len(failed)}")
    print(f"总耗时(秒): {time.perf_counter() - overall_t0:.3f}")

    print("\n精度不一致样例详情:")
    if not precision_mismatches:
        print("无")
    else:
        for x in precision_mismatches:
            m = x["metrics"]
            tvr = m.get("triton_vs_reference", {})
            tvn = m.get("triton_vs_npu", {})
            print(
                {
                    "case_id": x["case_id"],
                    "category": x["category"],
                    "num_tokens": x["num_tokens"],
                    "num_experts": x["num_experts"],
                    "group_count": x["group_count"],
                    "k_group": x["k_group"],
                    "k": x["k"],
                    "group_select_mode": x["group_select_mode"],
                    "norm_type": x["norm_type"],
                    "dtype": x["dtype"],
                    "triton_vs_reference": {
                        "y_max_abs_diff": tvr.get("y_max_abs_diff"),
                        "y_tol": tvr.get("y_tol"),
                        "norm_max_abs_diff": tvr.get("norm_max_abs_diff"),
                        "norm_tol": tvr.get("norm_tol"),
                        "idx_equal": tvr.get("idx_equal"),
                        "idx_set_equal": tvr.get("idx_set_equal"),
                    },
                    "triton_vs_npu": {
                        "y_max_abs_diff": tvn.get("y_max_abs_diff"),
                        "y_tol": tvn.get("y_tol"),
                        "norm_max_abs_diff": tvn.get("norm_max_abs_diff"),
                        "norm_tol": tvn.get("norm_tol"),
                        "idx_equal": tvn.get("idx_equal"),
                        "idx_set_equal": tvn.get("idx_set_equal"),
                    },
                    "triton_ms": m.get("triton_ms"),
                    "reference_ms": m.get("reference_ms"),
                    "npu_ms": m.get("npu_ms"),
                }
            )


if __name__ == "__main__":
    main()
