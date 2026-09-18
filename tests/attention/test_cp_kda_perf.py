# Copyright © 2026 Huawei Technologies Co., Ltd.

"""
Context Parallel KDA performance test (single device).

Rationale
=========
In context parallel the per-rank workload is homogeneous: every rank holds a
local chunk of the same shape and runs the same triton kernels. Only the CP
state values (and which CP kernels fire) depend on the rank position:

- fwd: pre_process_fwd runs on non-last ranks; merge_fwd on non-first ranks.
- bwd: pre_process_bwd runs on non-first ranks; merge_bwd on non-last ranks.

So a "middle" rank executes all four CP kernels and the longest merge loops
(heaviest per-rank case). This test simulates one virtual rank on a single
device by:

1. Building the real CP context (cp/context.py) for the chosen rank from the
   global cu_seqlens, exactly as in real CP.
2. Running chunk_kda with cp_context on the rank's local chunk, so the CP
   pre-process/merge triton kernels execute in the profiled region.
3. Replacing dist collectives with an in-process gather
   (test_cp_kda_sim.SingleProcessCPSimulator). Communication time is out of
   scope here (not a triton kernel); the gather only feeds the merge kernels
   with correctly-shaped inputs.

A no-CP baseline variant (identical local shapes, cp_context omitted) is
included so the CP-kernel overhead can be read directly from the profile.

No accuracy verification: values only need valid shapes/finite ranges.
"""

import os
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.append(os.path.dirname(__file__))
from triton_ascend_kernels.attention.fla.kda import chunk_kda
from test_common import profiling_test
from test_cp_kda_sim import SingleProcessCPSimulator
from conftest import skip_if_not_arch35


def get_device_type():
    if hasattr(torch, "npu") and torch.npu.is_available():
        return "npu"
    elif torch.cuda.is_available():
        return "cuda"
    return "cpu"


device_type = get_device_type()
device = "npu" if device_type == "npu" else "cuda"


RANK_POS = {
    "first": lambda w: 0,
    "last": lambda w: w - 1,
    "middle": lambda w: w // 2,
    "solo": lambda w: 0,
}


@pytest.mark.parametrize(
    (
        "world_size",
        "T_global",
        "H",
        "D",
        "cu_seqlens_global",
        "rank_pos",
        "state_v_first",
        "use_cp",
        "dtype",
    ),
    [
        pytest.param(
            *t,
            id=(
                "cp{}-T{}-H{}-D{}-{}-{}-svf{}-cpon{}".format(
                    t[0],
                    t[1],
                    t[2],
                    t[3],
                    "varlen" if t[4] else "single",
                    t[5],
                    int(t[6]),
                    int(t[7]),
                )
            ),
        )
        for t in [
            # CP-mode single-rank workloads.
            # Note: "middle" covers all 4 CP kernels only for W>=4; for W=2 it
            # degenerates to the last rank (merge_fwd + pre_process_bwd only).
            (
                2,
                16384,
                96,
                128,
                None,
                "middle",
                False,
                True,
                torch.bfloat16,
            ),  # local T=8192
            (
                4,
                16384,
                96,
                128,
                None,
                "middle",
                False,
                True,
                torch.bfloat16,
            ),  # local T=4096, all 4 CP kernels
            (
                8,
                32768,
                96,
                128,
                None,
                "middle",
                False,
                True,
                torch.bfloat16,
            ),  # local T=4096, longest merge chains
            # varlen with a sequence cut across the rank boundary
            (
                2,
                8192,
                96,
                128,
                [0, 3000, 7000, 8192],
                "middle",
                False,
                True,
                torch.bfloat16,
            ),
            # transposed state layout
            (2, 16384, 96, 128, None, "middle", True, True, torch.bfloat16),
            # rank-position asymmetry: first rank (no fwd merge / no bwd pre-process)
            (4, 16384, 96, 128, None, "first", False, True, torch.bfloat16),
            # no-CP baselines of the same local shapes (CP kernel overhead = cp - baseline)
            (2, 16384, 96, 128, None, "middle", False, False, torch.bfloat16),
            (4, 16384, 96, 128, None, "middle", False, False, torch.bfloat16),
            # no-CP SAME-GLOBAL-SCALE baselines (whole sequence on one device):
            # speedup vs the CP cases above = t_noncp(T) / t_cp_rank(T/W),
            # e.g. cp8-T32768-middle vs cp1-T32768-solo.
            (1, 32768, 96, 128, None, "solo", False, False, torch.bfloat16),
            (1, 16384, 96, 128, None, "solo", False, False, torch.bfloat16),
        ]
    ],
)
@skip_if_not_arch35
def test_cp_kda_perf(
    world_size: int,
    T_global: int,
    H: int,
    D: int,
    cu_seqlens_global: list[int] | None,
    rank_pos: str,
    state_v_first: bool,
    use_cp: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    os.environ["TRITON_F32_DEFAULT"] = "ieee"

    assert (
        T_global % world_size == 0
    ), f"T_global={T_global} must be divisible by world_size={world_size}"
    rank = RANK_POS[rank_pos](world_size)
    chunk = T_global // world_size
    start, end = rank * chunk, (rank + 1) * chunk
    T_local = end - start

    # Real CP context for this virtual rank (cu_seqlens partitioning logic)
    cu_list = cu_seqlens_global if cu_seqlens_global is not None else [0, T_global]
    cu_global = torch.LongTensor(cu_list).to(device)
    sim = SingleProcessCPSimulator(world_size)
    sim.rank = rank
    ctx = sim.build_context(cu_global, rank)
    local_cu = ctx.cu_seqlens

    print(
        f"\n[CP perf] W={world_size} rank={rank} ({rank_pos}), "
        f"local chunk [{start}, {end}), local cu_seqlens={ctx.cu_seqlens_cpu.tolist()}, "
        f"pre_num_ranks={ctx.pre_num_ranks}, post_num_ranks={ctx.post_num_ranks}, "
        f"state_v_first={state_v_first}, use_cp={use_cp}"
    )

    # Local-rank inputs (homo across ranks; values only need valid ranges)
    q = torch.randn((1, T_local, H, D), dtype=dtype, device=device)
    k = torch.randn((1, T_local, H, D), dtype=dtype, device=device)
    v = torch.randn((1, T_local, H, D), dtype=dtype, device=device)
    g = torch.randn((1, T_local, H, D), dtype=dtype, device=device)
    beta = torch.rand(
        (1, T_local, H), dtype=dtype, device=device
    )  # sigmoid applied in kernel
    A_log = torch.log(
        torch.randn(1, 1, H, 1, dtype=torch.float32, device=device).uniform_(1, 16)
    )
    dt_bias = torch.randn(H * D, dtype=torch.float32, device=device)
    do = torch.randn_like(v)

    q_ = q.clone().requires_grad_(True)
    k_ = k.clone().requires_grad_(True)
    v_ = v.clone().requires_grad_(True)
    g_ = g.clone().requires_grad_(True)
    beta_ = beta.clone().requires_grad_(True)

    def fn_triton():
        q_.grad = k_.grad = v_.grad = g_.grad = beta_.grad = None
        o, _ = chunk_kda(
            q=q_,
            k=k_,
            v=v_,
            g=g_,
            beta=beta_,
            A_log=A_log,
            dt_bias=dt_bias,
            cp_context=ctx if use_cp else None,
            cu_seqlens=local_cu,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            safe_gate=True,
            lower_bound=-5.0,
            state_v_first=state_v_first,
        )
        (o * do).sum().backward()

    with sim.patch():
        profiling_test(fn_triton, device_type, device)
