import itertools
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
import torch
import triton
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from kernel.addmm import triton_addmm as triton_addmm_org
from kernel.addmm_opt import triton_addmm as triton_addmm
from kernel.addmm_opt import addmm_kernel_autotune

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "npu"
    if torch.npu.is_available()
    else "cpu"
)

# ====================== 测试配置 ======================
M_LIST = [1, 15, 495]
N_LIST = [1, 160, 5333]
K_LIST = [63, 96, 196, 1024, 1536]
SCALARS = {
    torch.float32: [
        [0.001, -0.999],
        [-0.999, 1.001],
        [100.001, -1.001],
        [-100.999, 1.001],
    ],
    torch.float16: [[0.001, -0.999], [-0.999, 1.001]],
    torch.float8_e4m3fn: [[0.001, -0.999], [-0.999, 1.001]],
    torch.float8_e5m2: [[0.001, -0.999], [-0.999, 1.001]],
}
DTYPES = [torch.float32, torch.float16, torch.float8_e4m3fn, torch.float8_e5m2]
SEEDS = [3]

# 精度标准
RTOL = {
    torch.float32: 1e-5,
    torch.float16: 1e-3,
    torch.float8_e4m3fn: 1e-3,
    torch.float8_e5m2: 1e-3,
}
ATOL = {
    torch.float32: 1e-5,
    torch.float16: 1e-3,
    torch.float8_e4m3fn: 1e-3,
    torch.float8_e5m2: 1e-3,
}

# 性能测试标准
PERFORMANCE_THRESHOLD = 0.9  # 0.9 * AscendC
WARMUP = 0
ITER = 1


def torch_addmm(
    x1: torch.Tensor, x2: torch.Tensor, bias: torch.Tensor, alpha: float, beta: float
):
    """torch 实现"""
    return torch.addmm(bias, x1, x2, beta=beta, alpha=alpha)


def run_example(
    M: int,
    N: int,
    K: int,
    alpha: float,
    beta: float,
    DTYPE: torch.dtype,
    seed: int = 123,
):
    torch.manual_seed(seed)

    # 构造数据
    x1 = torch.randn(M, K, dtype=torch.float32).to(DTYPE)
    x2 = torch.randn(K, N, dtype=torch.float32).to(DTYPE)
    bias = torch.randn(M, N, dtype=torch.float32).to(DTYPE)

    # 运行
    y_torch = torch_addmm(x1, x2, bias, alpha, beta).to(torch.float32)
    y_triton = triton_addmm(x1, x2, bias, alpha, beta).cpu().to(torch.float32)

    # 校验
    ok = torch.allclose(y_triton, y_torch, rtol=RTOL[DTYPE], atol=ATOL[DTYPE])
    max_err = torch.max(torch.abs(y_triton - y_torch)).item()
    print(
        f"📌 M={M:4d} N={N:4d} K={K:4d} | dtype={DTYPE} | alpha={alpha:.4f} beta={beta:.4f}"
    )
    print(f"   精度：{'✅ PASS' if ok else '❌ FAIL'} | 最大误差: {max_err:.6f}\n")


# ====================== 函数3：pytest 精度测试 ======================
test_cases = []
for dtype in DTYPES:
    # 每个 dtype 取自己对应的 scalar list
    scalars = SCALARS[dtype]
    # 组合：M × N × K × dtype × scalar
    cases_for_dtype = list(
        itertools.product(M_LIST, N_LIST, K_LIST, scalars, [dtype], SEEDS)
    )
    test_cases.extend(cases_for_dtype)


@pytest.mark.parametrize("M, N, K, scalar, DTYPE, SEED", test_cases)
def test_accuracy_triton_addmm(M, N, K, scalar, DTYPE, SEED):
    alpha = scalar[0]
    beta = scalar[1]
    run_example(M, N, K, alpha, beta, DTYPE, SEED)


configs = []
for m, n, k in [[495, 5333, 1536], [64, 512, 128], [16, 64, 24]]:
    for block_m, block_n in [
        [32, 32],
        [64, 64],
        [128, 128],
        [192, 192],
        [32, 64],
        [64, 128],
        [128, 192],
    ]:
        configs.append(
            triton.testing.Benchmark(
                # argument names to use as an x-axis for the plot
                x_names=[
                    "BLOCK_K",
                ],
                x_vals=[
                    32,
                    64,
                    96,
                    128,
                    256,
                    512,
                ],  # different possible values for `x_name`
                line_arg="provider",
                # argument name whose value corresponds to a different line in the plot
                # possible values for `line_arg``
                line_vals=["torch", "triton"],
                # label name for the lines
                line_names=["torch", "triton"],
                # line styles
                styles=[("green", "-"), ("blue", "-")],
                ylabel="runtime(ms)",  # label name for the y-axis
                plot_name=f"addmm-performance-{m}-{n}-{k}-{block_m}-{block_n}",
                # name for the plot. Used also as a file name for saving the plot.
                args={
                    "M": m,
                    "N": n,
                    "K": k,
                    "BLOCK_M": block_m,
                    "BLOCK_N": block_n,
                },
            )
        )


def benchmark_perf(M, N, K, BLOCK_M, BLOCK_N, BLOCK_K, provider):
    DTYPE = torch.float16
    alpha, beta = 1.218, 1.0  # 1.0会调用matmul, 非1.0会调用vector的muls

    x1 = torch.randn(M, K, dtype=DTYPE).to(DEVICE)
    x2 = torch.randn(K, N, dtype=DTYPE).to(DEVICE)
    bias = torch.randn(M, N, dtype=DTYPE).to(DEVICE)

    USE_AUTOTUNE = BLOCK_M == 0 or BLOCK_N == 0 or BLOCK_K == 0

    if provider == "torch":
        ms = triton.testing.do_bench(lambda: torch_addmm(x1, x2, bias, alpha, beta))
    if provider == "triton":
        if USE_AUTOTUNE:
            ms = triton.testing.do_bench(
                lambda: triton_addmm(x1, x2, bias, alpha, beta)
            )
        else:
            ms = triton.testing.do_bench(
                lambda: triton_addmm(
                    x1, x2, bias, alpha, beta, BLOCK_M, BLOCK_N, BLOCK_K
                )
            )

    return ms


@triton.testing.perf_report(configs)
def do_bench_perf(M, N, K, BLOCK_M, BLOCK_N, BLOCK_K, provider):
    return benchmark_perf(M, N, K, BLOCK_M, BLOCK_N, BLOCK_K, provider)


def run_perf_testcase(caseId, perfMod, BLOCK_M, BLOCK_N, BLOCK_K):
    """性能测试函数"""
    """caseId: 0: large, 1: middle, 2: small"""
    """perfMode: bit0: run triton, bit1: run torch """
    assert (
        caseId == 0 or caseId == 1 or caseId == 2
    ), "Error input caseId={}, expect in [0, 1, 2]".format(caseId)

    # 性能测试使用最大矩阵，最能体现性能
    MKN_LIST = [[495, 5333, 1536], [64, 512, 128], [16, 64, 24]]
    M, K, N = MKN_LIST[caseId]  # caseId: 0: large, 1: middle, 2: small
    DTYPE = torch.float16

    print("\n" + "=" * 60)
    print(" Triton Addmm 性能测试 caseId={} M={} N={} K={}".format(caseId, M, N, K))
    print("=" * 60)

    """perfMode: bit0: run triton, bit1: run torch"""
    # 构造输入
    x1 = torch.randn(M, K, dtype=DTYPE).to(DEVICE)
    x2 = torch.randn(K, N, dtype=DTYPE).to(DEVICE)
    bias = torch.randn(M, N, dtype=DTYPE).to(DEVICE)

    # 测速
    t_torch = (
        benchmark_perf(M, N, K, BLOCK_M, BLOCK_N, BLOCK_K, "torch")
        if perfMod > 1
        else 0
    )

    t_triton = (
        benchmark_perf(M, N, K, BLOCK_M, BLOCK_N, BLOCK_K, "triton")
        if perfMod % 2
        else 1e-12
    )

    # 性能倍率
    ratio = t_torch / t_triton
    meet_standard = ratio >= PERFORMANCE_THRESHOLD

    # 输出
    print(
        f"[矩阵尺寸] M={M}, N={N}, K={K}, BLOCK_M={BLOCK_M}, BLOCK_N={BLOCK_N}, BLOCK_K={BLOCK_K}"
    )
    print(f"[数据类型] {dtype}")
    print(f"[PyTorch]  平均耗时: {t_torch:>.3f} ms")
    print(f"[Triton]   平均耗时: {t_triton:>.3f} ms")
    print(f"[性能倍率] {ratio:.3f}x")
    print(f"[达标 0.9×AscendC] : {'✅ 满足' if meet_standard else '❌ 不满足'}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    print(
        "======== start time={} ========".format(
            datetime.now(timezone(timedelta(hours=8)))
        )
    )
    # 不输入参数, do_bench跑指定切块的性能
    if len(sys.argv) == 1:
        do_bench_perf.run(show_plots=True, print_data=True, save_path=".")

    # 运行精度用例
    if len(sys.argv) == 2:
        isRunAccu = len(sys.argv) == 2 and sys.argv[1] != 0
        if isRunAccu:
            for M, N, K, scalar, DTYPE, SEED in test_cases:
                alpha = scalar[0]
                beta = scalar[1]
                run_example(M, N, K, alpha, beta, DTYPE, SEED)

    # 运行autotune
    if len(sys.argv) == 4:
        M = int(sys.argv[1])
        N = int(sys.argv[2])
        K = int(sys.argv[3])
        ts = benchmark_perf(M, N, K, 0, 0, 0, "triton")
        # ==========================
        # 🔥 打印最终选择 + 性能
        # ==========================
        best_conf = addmm_kernel_autotune.best_config
        best_time = addmm_kernel_autotune.bench_time
        tflops = 2 * M * N * K / (best_time * 1e-3) / 1e12

        print("\n==================================================")
        print("           🚀 AUTO TUNE 最终结果                 ")
        print("==================================================")
        print(f"Shape: M={M}, N={N}, K={K}")
        print(f"BLOCK_M    = {best_conf.kwargs['BLOCK_M']}")
        print(f"BLOCK_N    = {best_conf.kwargs['BLOCK_N']}")
        print(f"BLOCK_K    = {best_conf.kwargs['BLOCK_K']}")
        print(f"num_warps  = {best_conf.num_warps}")
        print(f"num_stages = {best_conf.num_stages}")
        print(f"Best time  = {best_time:.4f} ms")
        print(f"TFLOPS     = {tflops:.4f}")
        print("==================================================\n")

    # 指定BLOCK_M, BLOCK_N, BLOCK_K,运行性能测试和Profiling
    if len(sys.argv) == 6:
        caseId = int(sys.argv[1]) if len(sys.argv) >= 2 else 0
        perfMod = int(sys.argv[2]) if len(sys.argv) >= 3 else 3
        BLOCK_M = int(sys.argv[3]) if len(sys.argv) >= 4 else 128
        BLOCK_N = int(sys.argv[4]) if len(sys.argv) >= 5 else 128
        BLOCK_K = int(sys.argv[5]) if len(sys.argv) >= 6 else 128
        run_perf_testcase(caseId, perfMod, BLOCK_M, BLOCK_N, BLOCK_K)

    print(
        "======== end time={} ========".format(
            datetime.now(timezone(timedelta(hours=8)))
        )
    )
