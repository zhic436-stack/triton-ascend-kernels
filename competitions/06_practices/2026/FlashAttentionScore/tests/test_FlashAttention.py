#!/usr/bin/env python3
"""
FlashAttention Benchmark - 使用 triton.testing.do_bench
"""
import math

import torch
import torch.nn.functional as F
import triton
import triton.testing

from kernel.FlashAttention import FlashAttention

# ============= 配置 =============
DEVICE = "npu:0"  # 或 'cuda:0'


def benchmark_flash_attention(
    batch, seq_len, head_dim, causal, dtype=torch.float32, provider="triton", eps=1e-6
):
    """
    测 FlashAttention 前向延迟
    返回: (avg_ms, tflops)
    """
    torch.manual_seed(42)
    q = torch.randn(batch, seq_len, head_dim, dtype=dtype, device=DEVICE)
    k = torch.randn(batch, seq_len, head_dim, dtype=dtype, device=DEVICE)
    v = torch.randn(batch, seq_len, head_dim, dtype=dtype, device=DEVICE)

    if provider == "triton":

        def fn():
            return FlashAttention.apply(q, k, v, causal, eps)

    elif provider == "torch":

        def fn():
            q4d = q.unsqueeze(1)  # (b, 1, n, d)
            k4d = k.unsqueeze(1)
            v4d = v.unsqueeze(1)
            return F.scaled_dot_product_attention(
                q4d,
                k4d,
                v4d,
                attn_mask=None,
                dropout_p=0.0,
                is_causal=causal,
                scale=1.0 / math.sqrt(head_dim),
            ).squeeze(1)

    else:
        raise ValueError(f"Unknown provider: {provider}")

    # 预热（先用几轮确保编译完成）
    for _ in range(10):
        try:
            _ = fn()
        except Exception as e:
            raise RuntimeError(f"Warmup failed: {e}") from e

    # do_bench 自动 warmup + 重复测量
    ms = triton.testing.do_bench(fn, rep=500, quantiles=None)

    # 计算 TFLOPS
    # FlashAttention FLOPs ≈ 4 * batch * seq_len^2 * head_dim
    flops = 4 * batch * seq_len * seq_len * head_dim
    tflops = flops / 1e12 / (ms / 1000)

    return ms, tflops


def main():
    print("=" * 90)
    print(f"FlashAttention Benchmark  (device={DEVICE})")
    print("=" * 90)

    # 测试用例
    test_cases = [
        ("small_model", 1, 512, 64, True),
        ("small_model", 1, 256, 256, True),
        ("small_model_batch", 8, 512, 64, True),
        ("seq_512", 1, 512, 128, True),
        ("seq_1024", 1, 1024, 128, True),
        ("glm_6b", 1, 2048, 128, True),
        ("multihead_256d", 1, 2048, 256, True),
        ("deepseek_v4_128d", 1, 4096, 128, True),
        ("deepseek_v4_256d", 1, 4096, 256, True),
        ("deepseek_v4_512d", 1, 4096, 512, True),
        ("deepseek_v4_batch8", 8, 4096, 256, True),
        ("deepseek_v4_batch16", 16, 4096, 256, True),
        ("glm_6b_seq8192", 1, 8192, 128, True),
        ("dim_72", 1, 1024, 72, True),  # 非2幂
        ("dim_96", 1, 1024, 96, True),  # 非2幂
        ("glm_6b_batch4", 4, 2048, 128, True),
        ("batch_8", 8, 2048, 128, True),
        ("nocausal", 1, 4096, 128, False),
        ("seq_16384", 1, 16384, 128, True),
        ("seq_32768", 1, 32768, 128, True),
    ]

    print(
        f"\n{'Name':<15} {'Ours(ms)':<12} {'Ours(TF)':<12} {'FA2(ms)':<12} {'FA2(TF)':<12} {'Speedup':<10}"
    )
    print("-" * 90)

    results = []
    for name, batch, seq_len, head_dim, causal in test_cases:
        try:
            # Triton 实现
            our_ms, our_tflops = benchmark_flash_attention(
                batch, seq_len, head_dim, causal, provider="triton"
            )

            # PyTorch FA2
            fa2_ms, fa2_tflops = benchmark_flash_attention(
                batch, seq_len, head_dim, causal, provider="torch"
            )

            speedup = fa2_ms / our_ms

            print(
                f"{name:<15} {our_ms:<12.4f} {our_tflops:<12.2f} "
                f"{fa2_ms:<12.4f} {fa2_tflops:<12.2f} {speedup:<10.3f}x"
            )

            results.append(
                {
                    "name": name,
                    "our_ms": our_ms,
                    "our_tflops": our_tflops,
                    "fa2_ms": fa2_ms,
                    "fa2_tflops": fa2_tflops,
                    "speedup": speedup,
                }
            )

        except Exception as e:
            print(f"{name:<15} ERROR: {e}")

    # 统计
    if results:
        valid = [r for r in results if r["speedup"] > 0]
        if valid:
            # 加权平均（按计算量加权）
            weights = [4 * 1 * r["name"].split("_")[-1].count(" ") for r in valid]
            avg_speedup = sum(r["speedup"] for r in valid) / len(valid)
            best = max(valid, key=lambda r: r["speedup"])
            worst = min(valid, key=lambda r: r["speedup"])

            print(f"\n{'=' * 90}")
            print(f"Summary:")
            print(f"  Avg speedup: {avg_speedup:.3f}x")
            print(f"  Best: {best['name']} ({best['speedup']:.3f}x)")
            print(f"  Worst: {worst['name']} ({worst['speedup']:.3f}x)")
            print(f"{'=' * 90}")


if __name__ == "__main__":
    main()
