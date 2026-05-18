import itertools
import sys
import time
from pathlib import Path
import torch
import triton
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from kernel.addmm import triton_addmm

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
}
DTYPES = [torch.float32, torch.float16]
SEEDS = [3]

# 精度标准
RTOL = {torch.float32: 1e-3, torch.float16: 1e-1}
ATOL = {torch.float32: 1e-4, torch.float16: 1e-1}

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
    x1 = torch.randn(M, K, dtype=DTYPE)
    x2 = torch.randn(K, N, dtype=DTYPE)
    bias = torch.randn(M, N, dtype=DTYPE)

    # 运行
    y_torch = torch_addmm(x1, x2, bias, alpha, beta)
    y_triton = triton_addmm(x1, x2, bias, alpha, beta)
    y_triton_cpu = y_triton.cpu()

    # 校验
    ok = torch.allclose(y_triton_cpu, y_torch, rtol=RTOL[DTYPE], atol=ATOL[DTYPE])
    max_err = torch.max(torch.abs(y_triton_cpu - y_torch)).item()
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
    for block_size in [32, 64, 128, 256]:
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
                plot_name=f"addmm-performance-{m}-{n}-{k}-{block_size}-{block_size}",
                # name for the plot. Used also as a file name for saving the plot.
                args={
                    "M": m,
                    "N": n,
                    "K": k,
                    "BLOCK_M": block_size,
                    "BLOCK_N": block_size,
                },
            )
        )


@triton.testing.perf_report(configs)
def benchmark_perf(M, N, K, BLOCK_M, BLOCK_N, BLOCK_K, provider):
    DTYPE = torch.float16
    alpha, beta = 1.218, 1.0  # 1.0会调用matmul, 非1.0会调用vector的muls

    x1 = torch.randn(M, K, dtype=DTYPE).to(DEVICE)
    x2 = torch.randn(K, N, dtype=DTYPE).to(DEVICE)
    bias = torch.randn(M, N, dtype=DTYPE).to(DEVICE)

    if provider == "torch":
        ms = triton.testing.do_bench(lambda: torch_addmm(x1, x2, bias, alpha, beta))
    if provider == "triton":
        ms = triton.testing.do_bench(
            lambda: triton_addmm(x1, x2, bias, alpha, beta, BLOCK_M, BLOCK_N, BLOCK_K)
        )

    return ms


def run_single_perf(
    M, N, K, DTYPE, alpha, beta, perfMod=3, BLOCK_M=128, BLOCK_N=128, BLOCK_K=128
):
    """perfMode: bit0: run triton, bit1: run torch"""
    # 构造输入
    x1 = torch.randn(M, K, dtype=DTYPE).to(DEVICE)
    x2 = torch.randn(K, N, dtype=DTYPE).to(DEVICE)
    bias = torch.randn(M, N, dtype=DTYPE).to(DEVICE)

    # benchmark 工具
    def run_benchmark(fn):
        for _ in range(WARMUP):
            fn()
        t0 = time.time()
        for _ in range(ITER):
            fn()
        return (time.time() - t0) / ITER

    # 测速
    t_torch = (
        run_benchmark(lambda: torch_addmm(x1, x2, bias, alpha, beta))
        if perfMod > 1
        else 0
    )
    t_triton = (
        run_benchmark(
            lambda: triton_addmm(x1, x2, bias, alpha, beta, BLOCK_M, BLOCK_N, BLOCK_K)
        )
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
    print(f"[PyTorch]  平均耗时: {t_torch*1000000:>.3f} us")
    print(f"[Triton]   平均耗时: {t_triton*1000000:>.3f} us")
    print(f"[性能倍率] {ratio:.3f}x")
    print(f"[达标 0.9×AscendC] : {'✅ 满足' if meet_standard else '❌ 不满足'}")
    print("=" * 60 + "\n")


def benchmark_single_perf(caseId, perfMod, BLOCK_M, BLOCK_N, BLOCK_K):
    """新增：性能测试函数"""
    """caseId: 0: large, 1: middle, 2: small"""
    """perfMode: bit0: run triton, bit1: run torch """
    assert (
        caseId == 0 or caseId == 1 or caseId == 2
    ), "Error input caseId={}, expect in [0, 1, 2]".format(caseId)

    # 性能测试使用最大矩阵，最能体现性能
    MKN_LIST = [[495, 5333, 1536], [64, 512, 128], [16, 64, 24]]
    M, K, N = MKN_LIST[caseId]  # caseId: 0: large, 1: middle, 2: small
    DTYPE = torch.float16
    alpha, beta = 1.218, 1.0  # 0.345

    print("\n" + "=" * 60)
    print(
        "                Triton Addmm 性能测试 caseId={} M={} N={} K={}".format(
            caseId, M, N, K
        )
    )
    print("=" * 60)

    run_single_perf(M, N, K, DTYPE, alpha, beta, perfMod, BLOCK_M, BLOCK_N, BLOCK_K)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        benchmark_perf.run(show_plots=True, print_data=True, save_path=".")

    # # 运行性能测试
    if len(sys.argv) > 1:
        caseId = int(sys.argv[1]) if len(sys.argv) >= 2 else 0
        perfMod = int(sys.argv[2]) if len(sys.argv) >= 3 else 3
        BLOCK_M = int(sys.argv[3]) if len(sys.argv) >= 4 else 128
        BLOCK_N = int(sys.argv[4]) if len(sys.argv) >= 5 else 128
        BLOCK_K = int(sys.argv[5]) if len(sys.argv) >= 6 else 128
        benchmark_single_perf(caseId, perfMod, BLOCK_M, BLOCK_N, BLOCK_K)

        # 运行精度用例
        isRunAccu = len(sys.argv) == 7 and sys.argv[6] != 0
        if isRunAccu:
            for M, N, K, scalar, DTYPE, SEED in test_cases:
                alpha = scalar[0]
                beta = scalar[1]
                run_example(M, N, K, alpha, beta, DTYPE, SEED)
