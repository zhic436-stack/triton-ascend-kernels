import os
import sys
import itertools
from pathlib import Path

import torch
import triton

sys.path.append(str(Path(__file__).parents[1]))
from kernel.add_rms_norm_dynamic_quant import (  # noqa: E402
    add_rms_norm_dynamic_quant,
    get_device,
    resolve_quant_spec,
)

DEVICE = get_device()


def synchronize(device=DEVICE):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "npu":
        torch.npu.synchronize()


# ========================= 参考实现 =========================
# 纯张量计算核心：交给 torch.compile 融成一个图，msprof op 视图里显示为单个整体算子。
# q_max / q_dtype / eps 作为编译期常量传入（仅 2 种 fp8 dtype，重编译开销可忽略）。
def _ref_core(x1, x2, gamma, smooth_scale, eps, q_max, q_dtype):
    x = (x1 + x2).float()
    rstd = torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps)
    y = x * rstd * gamma.float()
    t = y if smooth_scale is None else y * smooth_scale.float()
    amax = torch.max(torch.abs(t), dim=-1, keepdim=True).values
    out_scale = amax / q_max
    safe = torch.where(out_scale == 0, torch.ones_like(out_scale), out_scale)
    y_quant = (t / safe).to(q_dtype)
    return y_quant, out_scale.squeeze(-1)


# 设 REF_COMPILE=0 可退回 eager（调试/对照用）。fullgraph=True 强制单图，避免 graph break。
_USE_COMPILE = os.environ.get("REF_COMPILE", "1") != "0"
_ref_core_fn = torch.compile(_ref_core, fullgraph=True) if _USE_COMPILE else _ref_core


def ref_add_rms_norm_dynamic_quant(
    x1, x2, gamma, eps=1e-6, smooth_scale=None, quant_dtype=None, quant_max=None
):
    q_dtype, q_max = resolve_quant_spec(quant_dtype, quant_max)
    return _ref_core_fn(x1, x2, gamma, smooth_scale, eps, q_max, q_dtype)


def dequant(y_quant, out_scale):
    return y_quant.float() * out_scale.unsqueeze(-1)


def compute_error(y_pred, y_true):
    abs_err = torch.abs(y_pred - y_true)
    norm = torch.abs(y_true) + 1e-6
    rel_err = abs_err / norm
    return {
        "max_abs_err": torch.max(abs_err).item(),
        "mean_abs_err": torch.mean(abs_err).item(),
        "max_rel_err": torch.max(rel_err).item(),
        "mean_rel_err": torch.mean(rel_err).item(),
    }


# ---- FP8 档位距离：INT8 “|q_a - q_b| ≤ 1” 在 FP8 上的精确等价物 ----
# 把 fp8 值映射到“全部可表示值排序后的秩”，秩之差 = 相差几个量化档。
# 对幅值与近零都鲁棒（0 与最小 subnormal 相邻 → 距离 1，合法）。
_RANK_LUT_CACHE = {}


def _fp8_rank_lut(dtype):
    if dtype not in _RANK_LUT_CACHE:
        codes = torch.arange(256, dtype=torch.uint8)
        vals = codes.view(dtype).float()
        # NaN/Inf 推到最大端，避免污染有效值的秩（输出正常不会是 NaN/Inf）
        vals = torch.where(
            torch.isfinite(vals), vals, torch.full_like(vals, float("inf"))
        )
        rank = torch.empty(256, dtype=torch.long)
        rank[torch.argsort(vals)] = torch.arange(256)
        _RANK_LUT_CACHE[dtype] = rank
    return _RANK_LUT_CACHE[dtype]


def fp8_level_distance(yq, yq_ref):
    """逐元素量化档位距离 |rank(yq) - rank(yq_ref)|，在 CPU 上算（避开 NPU 算子支持问题）。"""
    lut = _fp8_rank_lut(yq.dtype)
    ca = yq.detach().cpu().reshape(-1).contiguous().view(torch.uint8).long()
    cb = yq_ref.detach().cpu().reshape(-1).contiguous().view(torch.uint8).long()
    return (lut[ca] - lut[cb]).abs()


def _gen(M, N, dtype, with_smooth=False):
    x1 = torch.randn(M, N, dtype=dtype, device=DEVICE)
    x2 = torch.randn(M, N, dtype=dtype, device=DEVICE)
    gamma = torch.rand(N, dtype=dtype, device=DEVICE) * 2 - 1
    smooth = (
        (torch.rand(N, dtype=dtype, device=DEVICE) * 0.5 + 0.5) if with_smooth else None
    )
    return x1, x2, gamma, smooth


# ============================== 精度测试 ==============================
def run_precision(configs, eps=1e-6):
    results = []
    for M, N, dtype, with_smooth, fmt in configs:
        if N * torch.finfo(dtype).bits // 8 > 65536:
            print(f"Skip {M}x{N} {dtype}: feature dim too large (>64KB)")
            continue
        x1, x2, gamma, smooth = _gen(M, N, dtype, with_smooth)

        yq, scale = add_rms_norm_dynamic_quant(
            x1, x2, gamma, eps, smooth_scale=smooth, quant_dtype=fmt
        )
        synchronize(DEVICE)
        yq_ref, scale_ref = ref_add_rms_norm_dynamic_quant(
            x1, x2, gamma, eps, smooth_scale=smooth, quant_dtype=fmt
        )

        # out_scale 直接比对（fp32，不离散）；y_quant 用“档位距离 ≤ 1”判据
        scale_err = compute_error(scale.float(), scale_ref.float())
        dist = fp8_level_distance(yq, yq_ref)
        max_dist = int(dist.max())
        frac_gt1 = (dist > 1).float().mean().item()

        passed = (scale_err["max_rel_err"] < 1e-2) and (max_dist <= 1)
        results.append((M, N, dtype, with_smooth, fmt, scale_err, max_dist, passed))
        status = "✓" if passed else "✗"
        sm = "smooth" if with_smooth else "      "
        print(
            f"{status} {fmt:<4} {str(dtype).split('.')[-1]:<8} M={M:<5} N={N:<5} {sm} "
            f"scale_rel={scale_err['max_rel_err']:.2e} "
            f"max_level_dist={max_dist} frac_gt1={frac_gt1:.2e}"
        )
    return results


# ============================== pytest 用例 ==============================
def test_basic():
    x1, x2, gamma, _ = _gen(8, 768, torch.float16)
    yq, scale = add_rms_norm_dynamic_quant(x1, x2, gamma)
    yq_ref, scale_ref = ref_add_rms_norm_dynamic_quant(x1, x2, gamma)
    assert yq.shape == (8, 768)
    assert scale.shape == (8,)
    assert yq.element_size() == 1
    assert compute_error(scale.float(), scale_ref.float())["max_rel_err"] < 1e-2
    assert fp8_level_distance(yq, yq_ref).max() <= 1


def test_both_formats():
    # e4m3 与 e5m2 两种量化格式，scale 应随各自 FP8_MAX(448 / 57344) 变化
    x1, x2, gamma, _ = _gen(8, 768, torch.float16)
    for fmt, exp_dtype in (("e4m3", torch.float8_e4m3fn), ("e5m2", torch.float8_e5m2)):
        yq, scale = add_rms_norm_dynamic_quant(x1, x2, gamma, quant_dtype=fmt)
        yq_ref, scale_ref = ref_add_rms_norm_dynamic_quant(
            x1, x2, gamma, quant_dtype=fmt
        )
        assert yq.dtype == exp_dtype
        assert compute_error(scale.float(), scale_ref.float())["max_rel_err"] < 1e-2
        assert fp8_level_distance(yq, yq_ref).max() <= 1
    # 同一输入：e5m2 范围大 → scale 更小（= amax/57344 < amax/448）
    _, s_e4m3 = add_rms_norm_dynamic_quant(x1, x2, gamma, quant_dtype="e4m3")
    _, s_e5m2 = add_rms_norm_dynamic_quant(x1, x2, gamma, quant_dtype="e5m2")
    assert torch.all(s_e5m2 <= s_e4m3 + 1e-12)


def test_with_smooth():
    x1, x2, gamma, smooth = _gen(8, 512, torch.float16, with_smooth=True)
    yq, scale = add_rms_norm_dynamic_quant(x1, x2, gamma, smooth_scale=smooth)
    yq_ref, scale_ref = ref_add_rms_norm_dynamic_quant(
        x1, x2, gamma, smooth_scale=smooth
    )
    assert compute_error(scale.float(), scale_ref.float())["max_rel_err"] < 1e-2
    assert fp8_level_distance(yq, yq_ref).max() <= 1


def test_multidim():
    B, T, N = 4, 16, 256
    x1 = torch.randn(B, T, N, dtype=torch.bfloat16, device=DEVICE)
    x2 = torch.randn(B, T, N, dtype=torch.bfloat16, device=DEVICE)
    gamma = torch.ones(N, dtype=torch.bfloat16, device=DEVICE)
    yq, scale = add_rms_norm_dynamic_quant(x1, x2, gamma)
    assert yq.shape == (B, T, N)
    assert scale.shape == (B, T)
    assert scale.dtype == torch.float32


def test_return_add():
    x1, x2, gamma, _ = _gen(4, 128, torch.float16)
    yq, scale, x_add = add_rms_norm_dynamic_quant(x1, x2, gamma, return_add=True)
    assert x_add.dtype == torch.float16
    assert torch.allclose(x_add, x1 + x2, rtol=1e-2, atol=1e-2)


def test_all_zero():
    # 全零输入：RMSNorm 输出 0，out_scale=0，量化结果应为 0（无 nan/inf）
    x1 = torch.zeros(4, 128, dtype=torch.float16, device=DEVICE)
    x2 = torch.zeros(4, 128, dtype=torch.float16, device=DEVICE)
    gamma = torch.ones(128, dtype=torch.float16, device=DEVICE)
    yq, scale = add_rms_norm_dynamic_quant(x1, x2, gamma)
    assert torch.all(scale == 0)
    assert torch.all(yq.float() == 0)


# ============================== 性能测试 ==============================
def benchmark(M, N, dtype):
    x1, x2, gamma, _ = _gen(M, N, dtype)

    def fn():
        return add_rms_norm_dynamic_quant(x1, x2, gamma)[0]

    for _ in range(10):
        _ = fn()
    ms = triton.testing.do_bench(fn, rep=100, quantiles=None)
    # 读 x1+x2 (2*elem) + 写 y_quant(1B) + 写 scale(忽略) ≈ (2*esz + 1) * M * N
    bytes_per_iter = (2 * x1.element_size() + 1) * M * N
    gbps = bytes_per_iter / 1e9 / (ms / 1000)
    return ms, gbps


def run_benchmarks():
    print("\n========== Performance Benchmark ==========")
    print(f"{'M':<6} {'N':<6} {'dtype':<9} {'ms':<10} {'GB/s':<10}")
    for M, N, dtype in [
        (1024, 768, torch.float16),
        (4096, 1024, torch.float16),
        (1024, 4096, torch.float16),
        (1024, 8192, torch.float16),
    ]:
        if N * torch.finfo(dtype).bits // 8 > 65536:
            continue
        ms, gbps = benchmark(M, N, dtype)
        print(f"{M:<6} {N:<6} {str(dtype).split('.')[-1]:<9} {ms:<10.3f} {gbps:<10.2f}")


# ============================== msprof op profiling ==============================
def profile_msprof(M, N, dtype, fmt, with_smooth, target, warmup, iters):
    """单一 shape 的稳态调用，配合 `msprof op --application=...` 采集。

    target: 'ref'(torch.compile 融成一个图) / 'triton' / 'both'。
    预热阶段触发 torch.compile 编译与 kernel autotune，避免编译开销被算进 profiling。
    """
    x1, x2, gamma, smooth = _gen(M, N, dtype, with_smooth)
    run_ref = target in ("ref", "both")
    run_tri = target in ("triton", "both")
    compiled = _USE_COMPILE and run_ref

    def step():
        if run_ref:
            _ = ref_add_rms_norm_dynamic_quant(
                x1, x2, gamma, smooth_scale=smooth, quant_dtype=fmt
            )
        if run_tri:
            _ = add_rms_norm_dynamic_quant(
                x1, x2, gamma, smooth_scale=smooth, quant_dtype=fmt
            )

    print(
        f"[prof] M={M} N={N} dtype={str(dtype).split('.')[-1]} fmt={fmt} "
        f"smooth={with_smooth} target={target} ref_compiled={compiled} "
        f"warmup={warmup} iters={iters}"
    )
    for _ in range(warmup):  # 触发编译 / autotune
        step()
    synchronize(DEVICE)
    for _ in range(iters):  # 稳态：msprof 采集这一段
        step()
    synchronize(DEVICE)
    print("[prof] done")


def _run_test_suite():
    Ms = [1, 16, 128, 1024]
    Ns = [128, 256, 512, 1024, 2048, 4096]
    dtypes = [torch.float16, torch.bfloat16]
    smooth_modes = [False, True]
    quant_fmts = ["e4m3", "e5m2"]
    configs = list(itertools.product(Ms, Ns, dtypes, smooth_modes, quant_fmts))
    print(f"Total precision cases: {len(configs)}")

    results = run_precision(configs)
    failed = [r for r in results if not r[-1]]
    if failed:
        print(f"\n{len(failed)} FAILED cases")
    else:
        print("\nAll precision tests passed!")

    test_both_formats()
    test_multidim()
    test_return_add()
    test_all_zero()
    print("both_formats / multidim / return_add / all_zero passed!")

    run_benchmarks()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="AddRmsNormDynamicQuant 测试 / profiling"
    )
    parser.add_argument(
        "--prof", action="store_true", help="只跑单一 shape 的稳态循环，供 msprof op 采集"
    )
    parser.add_argument("--target", choices=["ref", "triton", "both"], default="both")
    parser.add_argument("-M", type=int, default=1024)
    parser.add_argument("-N", type=int, default=4096)
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    parser.add_argument("--fmt", choices=["e4m3", "e5m2"], default="e4m3")
    parser.add_argument("--smooth", action="store_true")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()

    print(f"DEVICE = {DEVICE}")
    if args.prof:
        profile_msprof(
            args.M,
            args.N,
            getattr(torch, args.dtype),
            args.fmt,
            args.smooth,
            args.target,
            args.warmup,
            args.iters,
        )
    else:
        _run_test_suite()
