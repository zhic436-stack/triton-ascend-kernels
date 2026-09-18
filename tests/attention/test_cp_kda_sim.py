# Copyright © 2026 Huawei Technologies Co., Ltd.
# Based on flash-linear-attention: https://github.com/fla-org/flash-linear-attention
#
# This file contains code copied and/or modified from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li

"""
Single-process (single-NPU) simulation test for Context Parallel (CP) KDA.

Rationale
=========
The real CP test (test_cp_kda.py) requires a working HCCL process group. On
environments where device communication is unavailable, this test validates all
CP operator logic without initializing torch.distributed:

What is covered (identical code paths to real CP):
- cp/context.py: cu_seqlens partitioning per rank (get_cp_cu_seqlens with
  explicit world_size/rank, no process group needed).
- cp/chunk_delta_h.py kernels: pre_process_fwd_kernel_merged,
  pre_process_bwd_kernel_merged and merge_fwd_bwd_kernel (CP branch, including
  the rank / pre_num_ranks / post_num_ranks merge loop and STATE_V_FIRST).
- chunk_kda integration: cp_context override of cu_seqlens, compress_h0 /
  expand_h0, forward and backward.

What is replaced (numerically equivalent):
- dist.all_gather_into_tensor is monkeypatched with an in-process stack over a
  per-rank cache. Since all_gather of same-shaped tensors is exactly a stack,
  the gathered tensor is bit-identical to the real collective.
- dist.get_rank inside cp.chunk_delta_h is monkeypatched with the simulator's
  current virtual rank. FLACPContext.group is a non-None sentinel object so
  `is_cp_enabled` behaves as in real CP mode.

Execution order:
- Forward: rank 0 -> W-1. The bwd-preprocess merge reads only entries
  [rank-pre_num_ranks, rank-1] (already computed).
- Backward: rank W-1 -> 0. The fwd-preprocess merge reads only entries
  [rank+1, rank+post_num_ranks] (already computed).
Entries of ranks not yet executed are zero-filled; they are never read by the
merge kernel.

What is NOT covered: the HCCL collectives themselves (comm.py), which is
exactly the part that cannot run in this environment and contains no kernel
logic beyond dist wrappers.

Verification strategy
=====================
1. PRIMARY - CP simulation vs no-CP single-call baseline of the same kernels
   (only the CP pre-process/merge operators differ):
   - fp32 small test: decisive correctness check. The merge (M-matrix
     factorization) is mathematically equivalent to the baseline's incremental
     chunk recurrence; measured CP-vs-baseline error collapses to <1e-5
     (ratio threshold 1e-4). Any error beyond fp32 rounding is a real bug.
   - bf16 tests: regression thresholds. bf16 rounding-path differences
     amplified by per-dim gating + L2 norm yield ~0.3-2.5% divergence
     localized to state-passing-affected regions (rank-0 forward output and dq
     are exactly 0; fp32 error is <1e-5), i.e. numerics, not logic.
2. SECONDARY - vs naive_recurrent_kda ground truth: warning-only. The chunk
   kernels themselves show ~0.8-2.3% error vs naive under the adversarial CP
   input distribution (k=randn*10-50, per-head A_log) even without CP, so
   this cannot be a hard gate for CP operator validation.
"""

import contextlib
import importlib
import logging
import math
import os
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn.functional as F
import triton

from triton_ascend_kernels.attention.fla.kda import chunk_kda
from triton_ascend_kernels.attention.fla.kda.cp import chunk_delta_h as cp_chunk_delta_h
from triton_ascend_kernels.attention.fla.kda.cp.context import get_cp_cu_seqlens
from triton_ascend_kernels.attention.fla.kda.gate import (
    naive_kda_lowerbound_gate,
    naive_kda_gate,
)
from triton_ascend_kernels.attention.fla.kda.naive import naive_recurrent_kda
from triton_ascend_kernels.attention.fla.kda.fla_utils import (
    assert_close,
    device,
    logger,
)
from conftest import skip_if_not_arch35

logging.basicConfig(level=logging.INFO, format="%(message)s")


def _cp_impl_modules():
    """All CP chunk_delta_h implementation modules that product code may import
    from (e.g. experimental variants like chunk_delta_h_128). Each holds its own
    `all_gather_into_tensor` / `dist` bindings, so every one must be patched."""
    mods = [cp_chunk_delta_h]
    for name in ["chunk_delta_h_128"]:
        try:
            mods.append(
                importlib.import_module(
                    f"triton_ascend_kernels.attention.fla.kda.cp.{name}"
                )
            )
        except ImportError:
            pass
    return mods


GATE_KWARGS = dict(use_gate_in_kernel=True, safe_gate=True, lower_bound=-5.0)

# Primary check: CP simulation vs no-CP single-call baseline of the same
# kernels. Only the CP pre-process/merge operators differ. In fp32 the merge
# (M-matrix factorization) is mathematically equivalent to the baseline's
# incremental chunk recurrence: measured errors collapse to <1e-5, so the fp32
# test uses a tight ratio and is the decisive correctness check. In bf16 the
# different rounding paths, amplified by per-dim gating + L2 norm, yield
# ~0.3-2.5% divergence localized to state-passing-affected regions (measured:
# o<=0.7%, dv<=0.9%, db<=1.7% for CP2, larger for longer rank chains); those
# levels are regression thresholds, not correctness proofs.
CP_BASELINE_RATIO = {
    "o": 1e-2,
    "dq": 1e-2,
    "dk": 1e-2,
    "dv": 1.5e-2,
    "dg": 1e-2,
    "db": 3e-2,
}
CP_BASELINE_RATIO_FP32 = 1e-4

# Secondary sanity check vs naive recurrent ground truth. The chunk kernels
# themselves show ~0.8-2.3% error against naive under this adversarial input
# distribution (k=randn*10-50, per-head A_log), regardless of CP. Levels follow
# test_kda_chunk.py with headroom; violations are warnings, not failures.
NAIVE_SANITY_RATIO = {
    "o": 0.02,
    "dq": 0.02,
    "dk": 0.02,
    "dv": 0.02,
    "dg": 0.03,
    "db": 0.04,
}


class _FakeGroup:
    """Sentinel process group so FLACPContext.is_cp_enabled is True."""


class SingleProcessCPSimulator:
    """Simulates multi-rank CP execution inside one process."""

    def __init__(self, world_size: int):
        self.world_size = world_size
        self.rank = 0
        self._store: dict[int, torch.Tensor] = {}

    def reset(self) -> None:
        self._store.clear()

    def fake_all_gather_into_tensor(self, inp, out=None, group=None, async_op=False):
        # Real semantics: out[r] == rank r's inp. Cache the current rank's
        # contribution and zero-fill ranks that have not executed yet (their
        # entries are never read by the merge kernel).
        self._store[self.rank] = inp
        gathered = inp.new_zeros(self.world_size, *inp.shape)
        for r, t in self._store.items():
            gathered[r].copy_(t)
        return gathered, None

    def build_context(self, cu_seqlens, rank: int, conv1d_kernel_size=None):
        ctx = get_cp_cu_seqlens(
            cu_seqlens,
            world_size=self.world_size,
            rank=rank,
            conv1d_kernel_size=conv1d_kernel_size,
        )
        ctx.group = _FakeGroup()
        return ctx

    def patch(self):
        # Patch every implementation module so whichever one product code
        # imports from (chunk_delta_h or an experimental variant) is covered.
        stack = contextlib.ExitStack()
        for mod in _cp_impl_modules():
            stack.enter_context(
                mock.patch.object(
                    mod, "all_gather_into_tensor", self.fake_all_gather_into_tensor
                )
            )
            stack.enter_context(
                mock.patch.object(
                    mod, "dist", SimpleNamespace(get_rank=lambda group=None: self.rank)
                )
            )
        return stack


def _make_global_inputs(T: int, H: int, D: int, dtype, use_gate_in_kernel: bool):
    B = 1
    torch.manual_seed(42)
    q_global = torch.randn(B, T, H, D, device=device, dtype=dtype) + 1.0
    k_global = torch.randn(B, T, H, D, device=device, dtype=dtype) * 10.0 - 50.0
    v_global = torch.randn(B, T, H, D, device=device, dtype=dtype)
    if use_gate_in_kernel:
        g_global = torch.randn(B, T, H, D, device=device, dtype=dtype)
    else:
        g_global = F.logsigmoid(
            torch.randn(B, T, H, D, device=device, dtype=torch.float)
        ).clamp_(min=-5.0)
    beta_global = torch.randn(B, T, H, device=device, dtype=dtype).sigmoid()
    do_global = torch.randn(B, T, H, D, device=device, dtype=dtype)

    num_even_heads = triton.next_power_of_2(H)
    projection_size = H * D
    # Per-head variation in A_log is CRITICAL for catching backward kernel
    # bugs (see test_cp_kda.py for the rationale).
    if True:  # safe_gate branch, mirrors GATE_KWARGS
        A_log = torch.empty(num_even_heads, dtype=torch.float32, device=device)
        A_log[:H] = torch.log(
            torch.linspace(1, 8, H, dtype=torch.float32, device=device)
        )
    dt = torch.exp(
        torch.rand(projection_size, device=device) * (math.log(0.1) - math.log(0.001))
        + math.log(0.001)
    ).clamp_(min=1e-4)
    dt_bias = dt + torch.log(-torch.expm1(-dt))

    return dict(
        q=q_global,
        k=k_global,
        v=v_global,
        g=g_global,
        beta=beta_global,
        do=do_global,
        A_log=A_log,
        dt_bias=dt_bias,
    )


def _naive_reference(
    inputs, lengths, cu_seqlens_list, H, safe_gate, lower_bound, use_gate_in_kernel
):
    """Ground truth: per-sequence naive_recurrent_kda forward + backward."""
    q_global, k_global, v_global = inputs["q"], inputs["k"], inputs["v"]
    g_global, beta_global, do_global = inputs["g"], inputs["beta"], inputs["do"]
    A_log, dt_bias = inputs["A_log"], inputs["dt_bias"]

    ref_outputs = []
    for i in range(len(lengths)):
        seq_start, seq_end = cu_seqlens_list[i], cu_seqlens_list[i + 1]
        q_seq = q_global[:, seq_start:seq_end].clone().detach().requires_grad_(True)
        k_seq = k_global[:, seq_start:seq_end].clone().detach().requires_grad_(True)
        v_seq = v_global[:, seq_start:seq_end].clone().detach().requires_grad_(True)
        g_seq = g_global[:, seq_start:seq_end].clone().detach()
        beta_seq = (
            beta_global[:, seq_start:seq_end].clone().detach().requires_grad_(True)
        )
        do_seq = do_global[:, seq_start:seq_end].clone().detach()

        q_seq_norm = F.normalize(q_seq, p=2, dim=-1)
        k_seq_norm = F.normalize(k_seq, p=2, dim=-1)

        if use_gate_in_kernel:
            g_seq_input = g_seq.requires_grad_(True)
            if safe_gate and lower_bound is not None:
                g_processed = naive_kda_lowerbound_gate(
                    g_seq_input.to(torch.float),
                    A_log[:H].contiguous(),
                    dt_bias,
                    lower_bound=lower_bound,
                )
            else:
                g_processed = naive_kda_gate(
                    g_seq_input.to(torch.float),
                    A_log[:H].contiguous(),
                    dt_bias,
                )
            g_for_grad = g_seq_input
        else:
            if safe_gate and lower_bound is not None:
                g_processed = naive_kda_lowerbound_gate(
                    g_seq.to(torch.float),
                    A_log[:H].contiguous(),
                    dt_bias,
                    lower_bound=lower_bound,
                ).requires_grad_(True)
            else:
                g_processed = naive_kda_gate(
                    g_seq.to(torch.float),
                    A_log[:H].contiguous(),
                    dt_bias,
                ).requires_grad_(True)
            g_for_grad = g_processed

        o_seq, _ = naive_recurrent_kda(
            q=q_seq_norm,
            k=k_seq_norm,
            v=v_seq,
            g=g_processed,
            beta=beta_seq,
            initial_state=None,
            output_final_state=False,
        )
        ref_outputs.append(
            {
                "o": o_seq,
                "q": q_seq,
                "k": k_seq,
                "v": v_seq,
                "g": g_for_grad,
                "beta": beta_seq,
                "do": do_seq,
            }
        )

    all_dq, all_dk, all_dv, all_dg, all_db = [], [], [], [], []
    for item in ref_outputs:
        (item["o"] * item["do"]).sum().backward()
        all_dq.append(item["q"].grad.detach())
        all_dk.append(item["k"].grad.detach())
        all_dv.append(item["v"].grad.detach())
        all_dg.append(item["g"].grad.detach())
        all_db.append(item["beta"].grad.detach())

    return dict(
        o=torch.cat([item["o"].detach() for item in ref_outputs], dim=1),
        dq=torch.cat(all_dq, dim=1),
        dk=torch.cat(all_dk, dim=1),
        dv=torch.cat(all_dv, dim=1),
        dg=torch.cat(all_dg, dim=1),
        db=torch.cat(all_db, dim=1),
    )


def run_simulated_cp_test(
    world_size: int,
    test_name: str,
    T: int,
    H: int,
    D: int,
    lengths: list[int],
    dtype=torch.bfloat16,
    disable_recompute: bool = False,
    use_gate_in_kernel: bool = True,
    safe_gate: bool = True,
    lower_bound: float | None = None,
    state_v_first: bool = False,
):
    assert T % world_size == 0, f"T={T} must be divisible by world_size={world_size}"
    assert sum(lengths) == T, f"Sum of lengths {sum(lengths)} must equal T={T}"

    print(f"\n{'='*60}")
    print(f"[SIM] Test: {test_name}")
    print(
        f"[SIM] Config: T={T}, H={H}, D={D}, world_size={world_size}, "
        f"disable_recompute={disable_recompute}, state_v_first={state_v_first}"
    )
    print(f"[SIM] Sequence lengths: {lengths}")
    print(f"{'='*60}")

    inputs = _make_global_inputs(T, H, D, dtype, use_gate_in_kernel)
    cu_seqlens_list = [0] + torch.cumsum(torch.tensor(lengths), 0).tolist()
    cu_seqlens_global = torch.tensor(cu_seqlens_list, device=device, dtype=torch.long)

    # ---- Baseline: same kernels, single call, NO CP (isolates CP operators) ----
    q_b = inputs["q"].clone().detach().requires_grad_(True)
    k_b = inputs["k"].clone().detach().requires_grad_(True)
    v_b = inputs["v"].clone().detach().requires_grad_(True)
    g_b = inputs["g"].clone().detach().requires_grad_(True)
    beta_b = inputs["beta"].clone().detach().requires_grad_(True)
    do_b = inputs["do"].clone().detach()
    o_b, _ = chunk_kda(
        q=q_b,
        k=k_b,
        v=v_b,
        g=g_b,
        beta=beta_b,
        cu_seqlens=cu_seqlens_global,
        disable_recompute=disable_recompute,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=use_gate_in_kernel,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
        A_log=inputs["A_log"][:H].contiguous() if use_gate_in_kernel else None,
        dt_bias=inputs["dt_bias"] if use_gate_in_kernel else None,
        state_v_first=state_v_first,
    )
    o_b.backward(do_b)

    # ---- Reference: naive recurrent (ground truth, loose sanity only) ----
    ref = _naive_reference(
        inputs, lengths, cu_seqlens_list, H, safe_gate, lower_bound, use_gate_in_kernel
    )

    sim = SingleProcessCPSimulator(world_size)
    chunk = T // world_size
    rank_locals = []

    with sim.patch():
        # ---- Forward: rank 0 -> W-1 ----
        for rank in range(world_size):
            sim.rank = rank
            ctx = sim.build_context(cu_seqlens_global, rank)
            s, e = rank * chunk, (rank + 1) * chunk
            q_l = inputs["q"][:, s:e].clone().detach().requires_grad_(True)
            k_l = inputs["k"][:, s:e].clone().detach().requires_grad_(True)
            v_l = inputs["v"][:, s:e].clone().detach().requires_grad_(True)
            g_l = inputs["g"][:, s:e].clone().detach().requires_grad_(True)
            beta_l = inputs["beta"][:, s:e].clone().detach().requires_grad_(True)
            do_l = inputs["do"][:, s:e].clone().detach()

            print(
                f"[SIM rank {rank}] chunk: [{s}, {e}), "
                f"cu_seqlens: {ctx.cu_seqlens.tolist()}, "
                f"pre_num_ranks: {ctx.pre_num_ranks}, post_num_ranks: {ctx.post_num_ranks}"
            )

            o_l, _ = chunk_kda(
                q=q_l,
                k=k_l,
                v=v_l,
                g=g_l,
                beta=beta_l,
                cp_context=ctx,
                disable_recompute=disable_recompute,
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=use_gate_in_kernel,
                safe_gate=safe_gate,
                lower_bound=lower_bound,
                A_log=inputs["A_log"][:H].contiguous() if use_gate_in_kernel else None,
                dt_bias=inputs["dt_bias"] if use_gate_in_kernel else None,
                state_v_first=state_v_first,
            )
            rank_locals.append(
                dict(o=o_l, q=q_l, k=k_l, v=v_l, g=g_l, beta=beta_l, do=do_l)
            )

        # ---- Backward: rank W-1 -> 0 ----
        sim.reset()
        for rank in reversed(range(world_size)):
            sim.rank = rank
            d = rank_locals[rank]
            d["o"].backward(d["do"])

    # ---- Verification ----
    cp = dict(
        o=torch.cat([d["o"].detach() for d in rank_locals], dim=1),
        dq=torch.cat([d["q"].grad.detach() for d in rank_locals], dim=1),
        dk=torch.cat([d["k"].grad.detach() for d in rank_locals], dim=1),
        dv=torch.cat([d["v"].grad.detach() for d in rank_locals], dim=1),
        dg=torch.cat([d["g"].grad.detach() for d in rank_locals], dim=1),
        db=torch.cat([d["beta"].grad.detach() for d in rank_locals], dim=1),
    )
    baseline = dict(
        o=o_b.detach(),
        dq=q_b.grad.detach(),
        dk=k_b.grad.detach(),
        dv=v_b.grad.detach(),
        dg=g_b.grad.detach(),
        db=beta_b.grad.detach(),
    )

    # Primary check: CP vs no-CP baseline of the SAME kernels. Both paths share
    # every kernel except the CP pre-process/merge operators, so this isolates
    # the CP operator error.
    # Secondary check: vs naive ground truth at the loose levels used by
    # test_kda_chunk.py, amplified for this adversarial input distribution.
    print(f"[SIM {test_name}] Verifying results...")
    failed = False
    ratios = (
        {k: CP_BASELINE_RATIO_FP32 for k in CP_BASELINE_RATIO}
        if dtype == torch.float32
        else CP_BASELINE_RATIO
    )
    for name in ["o", "dq", "dk", "dv", "dg", "db"]:
        label = "Output" if name == "o" else name
        try:
            assert_close(f"CP:{label}", baseline[name], cp[name], ratio=ratios[name])
        except AssertionError as e:
            print(f"FAILED [{test_name}] CP-vs-baseline {name}: {e}")
            failed = True
        naive_ratio = NAIVE_SANITY_RATIO[name]
        # warning=True: chunk-vs-naive error is input-distribution dependent;
        # report the ratio but do not fail on it.
        assert_close(
            f"naive:{label}", ref[name], cp[name], ratio=naive_ratio, warning=True
        )
    assert not failed, f"[SIM {test_name}] Test Failed"
    print(f"PASS [SIM {test_name}]\n")


# ============================================================
# Test Scenarios (mirrored from test_cp_kda.py)
# ============================================================


@skip_if_not_arch35
def test_sim_cp2_small():
    """Fast smoke test of the simulation harness itself."""
    run_simulated_cp_test(
        world_size=2,
        test_name="SIM_CP2_Small",
        T=1024,
        H=4,
        D=128,
        lengths=[600, 424],
        dtype=torch.bfloat16,
        **GATE_KWARGS,
    )


@skip_if_not_arch35
def test_sim_cp2_small_fp32():
    """Decisive CP-operator correctness check.

    In fp32 the CP state merge (M-matrix factorization) is mathematically
    equivalent to the incremental chunk recurrence of the no-CP baseline, so
    any error beyond fp32 rounding (~1e-5) indicates a real bug in the CP
    operators rather than a bf16 precision artifact.
    """
    run_simulated_cp_test(
        world_size=2,
        test_name="SIM_CP2_Small_FP32",
        T=1024,
        H=4,
        D=128,
        lengths=[600, 424],
        dtype=torch.float32,
        **GATE_KWARGS,
    )


@skip_if_not_arch35
def test_sim_cp2_sequence_cut():
    """CP2: sequences cut across rank boundary."""
    run_simulated_cp_test(
        world_size=2,
        test_name="SIM_CP2_SequenceCut",
        T=10240,
        H=12,
        D=128,
        lengths=[3000, 4000, 3240],
        dtype=torch.bfloat16,
        **GATE_KWARGS,
    )


@skip_if_not_arch35
def test_sim_cp2_boundary_aligned():
    """CP2: sequence boundaries aligned with rank boundaries."""
    run_simulated_cp_test(
        world_size=2,
        test_name="SIM_CP2_BoundaryAligned",
        T=10240,
        H=12,
        D=128,
        lengths=[5120, 5120],
        dtype=torch.bfloat16,
        **GATE_KWARGS,
    )


@skip_if_not_arch35
def test_sim_cp4_complex():
    """CP4: complex sequence distribution, first sequence spans 3 ranks."""
    run_simulated_cp_test(
        world_size=4,
        test_name="SIM_CP4_Complex",
        T=10240,
        H=12,
        D=128,
        lengths=[7000, 3240],
        dtype=torch.bfloat16,
        **GATE_KWARGS,
    )


@skip_if_not_arch35
def test_sim_cp4_single_sequence():
    """CP4: single long sequence spanning all ranks."""
    run_simulated_cp_test(
        world_size=4,
        test_name="SIM_CP4_SingleSequence",
        T=10240,
        H=12,
        D=128,
        lengths=[10240],
        dtype=torch.bfloat16,
        **GATE_KWARGS,
    )


@skip_if_not_arch35
def test_sim_cp8_single_sequence():
    """CP8: single long sequence spanning all ranks.

    Heavy: holds the autograd graphs of all 8 virtual ranks on one device.
    Enabled only when SIM_CP_RUN_CP8=1.
    """
    if os.environ.get("SIM_CP_RUN_CP8", "0") != "1":
        pytest.skip("Set SIM_CP_RUN_CP8=1 to run this heavy single-device test")

    run_simulated_cp_test(
        world_size=8,
        test_name="SIM_CP8_SingleSequence",
        T=65536,
        H=12,
        D=128,
        lengths=[65536],
        dtype=torch.bfloat16,
        **GATE_KWARGS,
    )


@skip_if_not_arch35
def test_sim_cp2_many_short_sequences():
    """CP2: many short sequences."""
    run_simulated_cp_test(
        world_size=2,
        test_name="SIM_CP2_ManyShortSequences",
        T=10240,
        H=12,
        D=128,
        lengths=[1000, 1500, 2000, 2500, 1240, 1000, 1000],
        dtype=torch.bfloat16,
        **GATE_KWARGS,
    )


@skip_if_not_arch35
def test_sim_cp2_disable_recompute():
    """CP2: disable_recompute=True."""
    run_simulated_cp_test(
        world_size=2,
        test_name="SIM_CP2_DisableRecompute",
        T=10240,
        H=12,
        D=128,
        lengths=[3000, 4000, 3240],
        dtype=torch.bfloat16,
        disable_recompute=True,
        **GATE_KWARGS,
    )


# ============================================================
# Transpose State Layout Tests
# ============================================================


@skip_if_not_arch35
def test_sim_cp2_state_v_first():
    """CP2: state_v_first=True with sequence cut."""
    run_simulated_cp_test(
        world_size=2,
        test_name="SIM_CP2_TransposeState",
        T=10240,
        H=12,
        D=128,
        lengths=[3000, 4000, 3240],
        dtype=torch.bfloat16,
        state_v_first=True,
        **GATE_KWARGS,
    )


@skip_if_not_arch35
def test_sim_cp4_state_v_first():
    """CP4: state_v_first=True with single long sequence."""
    run_simulated_cp_test(
        world_size=4,
        test_name="SIM_CP4_TransposeState",
        T=10240,
        H=12,
        D=128,
        lengths=[10240],
        dtype=torch.bfloat16,
        state_v_first=True,
        **GATE_KWARGS,
    )
