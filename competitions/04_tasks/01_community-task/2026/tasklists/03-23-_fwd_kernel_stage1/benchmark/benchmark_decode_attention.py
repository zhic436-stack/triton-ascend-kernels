"""
Performance benchmark for DecodeAttention Stage1
Includes profiling and automatic result parsing
"""

import glob
import json
import math
import os
import shutil
import sys
import time

import pytest
import torch
import torch_npu
import triton
import triton.language as tl

sys.path.append("..")
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kernel.triton_decode_attention import decode_attention_fwd_stage1, select_block_n
from common.test_common import convert_tensor_with_device_type, profiling_test

# ==============================================================================
# Benchmark Configurations
# ==============================================================================

BENCHMARK_CASES = [
    (2, 8, 2, 128, 128, 16, 2, "Official acceptance case"),
    (1, 8, 2, 64, 128, 16, 1, "Short seq single split"),
    (2, 8, 2, 256, 128, 32, 4, "Medium seq"),
    (2, 8, 2, 512, 128, 64, 4, "Medium-long seq"),
    (4, 16, 4, 1024, 128, 64, 8, "Long seq"),
    (8, 32, 8, 2048, 128, 128, 16, "Very long seq"),
    (16, 32, 8, 4096, 128, 128, 16, "Large batch long seq"),
]


# ==============================================================================
# Benchmark Functions
# ==============================================================================


def run_benchmark(
    q,
    k_buffer,
    v_buffer,
    att_out,
    req_to_tokens,
    b_seq_len,
    sm_scale,
    page_size,
    logit_cap,
    num_kv_splits,
    use_1d_grid,
):
    """Single benchmark run."""
    decode_attention_fwd_stage1(
        q,
        k_buffer,
        v_buffer,
        att_out,
        req_to_tokens,
        b_seq_len,
        sm_scale,
        page_size,
        logit_cap,
        num_kv_splits=num_kv_splits,
        use_1d_grid=use_1d_grid,
    )


@pytest.mark.benchmark
@pytest.mark.parametrize("config", BENCHMARK_CASES)
def test_benchmark(config):
    """
    Benchmark performance for various configurations.
    """
    (
        batch,
        num_heads,
        num_kv_heads,
        seq_len,
        head_dim,
        page_size,
        num_kv_splits,
        desc,
    ) = config

    device = "npu"
    torch.manual_seed(42)

    q = torch.randn(batch, num_heads, head_dim, dtype=torch.float16, device=device)
    k_buffer = torch.randn(
        seq_len, num_kv_heads, head_dim, dtype=torch.float16, device=device
    )
    v_buffer = torch.randn(
        seq_len, num_kv_heads, head_dim, dtype=torch.float16, device=device
    )
    att_out = torch.zeros(
        batch,
        num_heads,
        num_kv_splits,
        head_dim + 1,
        dtype=torch.float32,
        device=device,
    )

    max_page_num = (seq_len + page_size - 1) // page_size
    req_to_tokens = (
        torch.arange(max_page_num, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .repeat(batch, 1)
    )
    b_seq_len = torch.full((batch,), seq_len, dtype=torch.int32, device=device)

    sm_scale = 1.0 / math.sqrt(head_dim)
    block_n = select_block_n(seq_len, num_kv_splits, head_dim)

    print(f"\n{'='*70}")
    print(f"Benchmark: {desc}")
    print(
        f"  Config: batch={batch}, heads={num_heads}, seq={seq_len}, "
        f"head_dim={head_dim}, splits={num_kv_splits}"
    )
    print(f"  Dynamic BLOCK_N: {block_n}")
    print(f"  Grid: 1D ({batch * num_heads * num_kv_splits} programs)")
    print(f"{'='*70}")

    # Warmup
    for _ in range(10):
        run_benchmark(
            q,
            k_buffer,
            v_buffer,
            att_out,
            req_to_tokens,
            b_seq_len,
            sm_scale,
            page_size,
            0.0,
            num_kv_splits,
            True,
        )
    torch.npu.synchronize()

    # Benchmark
    rounds = 100
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(rounds):
        run_benchmark(
            q,
            k_buffer,
            v_buffer,
            att_out,
            req_to_tokens,
            b_seq_len,
            sm_scale,
            page_size,
            0.0,
            num_kv_splits,
            True,
        )
    torch.npu.synchronize()
    end = time.perf_counter()

    avg_us = (end - start) * 1000000 / rounds
    print(f"  End-to-end average: {avg_us:.2f} us")

    # Official profiler
    result_dir = "./result_dir"
    if os.path.exists(result_dir):
        shutil.rmtree(result_dir)

    def fn_triton(data, input_data):
        decode_attention_fwd_stage1(
            **{k: v for k, v in input_data.items() if k != "grid"}
        )

    # Prepare data for profiling_test
    input_data = {
        "q": q,
        "k_buffer": k_buffer,
        "v_buffer": v_buffer,
        "att_out": att_out,
        "req_to_tokens": req_to_tokens,
        "b_seq_len": b_seq_len,
        "sm_scale": sm_scale,
        "page_size": page_size,
        "logit_cap": 0.0,
        "num_kv_splits": num_kv_splits,
        "use_1d_grid": True,
    }

    profiling_test(fn_triton, ({}, input_data))
    print(f"  Profiler completed")

    # Parse results
    parse_profiler_results()


def parse_profiler_results():
    """Parse profiler output and display top kernel times."""
    result_dir = "./result_dir"

    print(f"\n{'='*70}")
    print(f"Profiler Results")
    print(f"{'='*70}")

    if not os.path.exists(result_dir):
        print("No result directory found")
        return None

    subdirs = [d for d in glob.glob(os.path.join(result_dir, "*")) if os.path.isdir(d)]
    if not subdirs:
        print("No subdirectories found")
        return None

    subdirs.sort(key=lambda x: os.path.getmtime(x), reverse=True)
    latest_dir = subdirs[0]

    all_jsons = []
    for root, _, files in os.walk(latest_dir):
        for f in files:
            if f.endswith(".json"):
                all_jsons.append(os.path.join(root, f))

    kernel_times = []
    for jf in all_jsons:
        try:
            with open(jf, "r") as f:
                data = json.load(f)
            if isinstance(data, dict) and "traceEvents" in data:
                for e in data["traceEvents"]:
                    name = e.get("name", "")
                    dur = e.get("dur", 0)
                    if dur > 0 and any(
                        k in name.lower()
                        for k in ["kernel", "stage1", "triton", "decode"]
                    ):
                        kernel_times.append((name, dur))
        except Exception as e:
            print(f"解析失败 {jf}: {e}")
            pass

    if not kernel_times:
        print("No kernel times found")
        return None

    kernel_times.sort(key=lambda x: x[1])

    print(f"\nTop kernels (sorted by duration):")
    for i, (name, dur) in enumerate(kernel_times[:10]):
        marker = ">>>" if i == 0 else "   "
        print(f"{marker} {i+1:<3} {name[:55]:<58} {dur:.3f} us")

    fastest = kernel_times[0][1]
    print(f"\n{'='*70}")
    print(f"Fastest kernel on-chip time: {fastest:.3f} us")
    print(f"Target: <= 2.812 us")

    if fastest <= 2.812:
        print(f"🎉 Performance target achieved!")
    else:
        gap = fastest / 2.812
        print(f"Not met (gap: {gap:.1f}x)")
    print(f"{'='*70}")

    return fastest


@pytest.mark.benchmark
def test_official_acceptance_case():
    """
    Official acceptance test case from task document.
    Must achieve <= 2.812 us.
    """
    pt_file = "test__fwd_kernel_stage1_v3.pt"

    if not os.path.exists(pt_file):
        pytest.skip(f"Pt file {pt_file} not found")

    data = torch.load(pt_file, map_location="cpu", weights_only=False)
    input_data = convert_tensor_with_device_type(data["npu_input"]["input_data"], "npu")

    print(f"\n{'='*70}")
    print(f"Official Acceptance Case")
    print(f"  Grid: {data['npu_input']['grid']}")
    print(f"  Lk={input_data['Lk']}, Lv={input_data['Lv']}")
    print(f"{'='*70}")

    # Warmup
    for _ in range(10):
        decode_attention_fwd_stage1(
            q=input_data["Q"],
            k_buffer=input_data["K_Buffer"],
            v_buffer=input_data["V_Buffer"],
            att_out=input_data["Att_Out"],
            req_to_tokens=input_data["Req_to_tokens"],
            b_seq_len=input_data["B_Seqlen"],
            sm_scale=input_data["sm_scale"],
            page_size=input_data["PAGE_SIZE"],
            logit_cap=input_data["logit_cap"],
            num_kv_splits=input_data["NUM_KV_SPLITS"],
            use_1d_grid=False,  # Match official test grid format
        )
    torch.npu.synchronize()

    # Benchmark
    rounds = 100
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(rounds):
        decode_attention_fwd_stage1(
            q=input_data["Q"],
            k_buffer=input_data["K_Buffer"],
            v_buffer=input_data["V_Buffer"],
            att_out=input_data["Att_Out"],
            req_to_tokens=input_data["Req_to_tokens"],
            b_seq_len=input_data["B_Seqlen"],
            sm_scale=input_data["sm_scale"],
            page_size=input_data["PAGE_SIZE"],
            logit_cap=input_data["logit_cap"],
            num_kv_splits=input_data["NUM_KV_SPLITS"],
            use_1d_grid=False,
        )
    torch.npu.synchronize()
    end = time.perf_counter()

    avg_us = (end - start) * 1000000 / rounds
    print(f"  End-to-end average: {avg_us:.2f} us")

    # Parse profiler
    try:
        parse_profiler_results()
    except Exception as e:
        print(f"解析失败: {e}")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-m", "benchmark"])
