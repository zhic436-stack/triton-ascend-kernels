# Copyright © 2026 Huawei Technologies Co., Ltd.
import sys
from itertools import product
from pathlib import Path
import torch
import torch_npu
import triton
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from kernel.per_token_group_quant_fp8_opt import triton_per_token_group_quant_fp8
from kernel.per_token_group_quant_fp8_opt import _per_token_group_quant_fp8_autotune

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "npu"
    if torch.npu.is_available()
    else "cpu"
)

NUM_TOKENS = [7, 2050]
DIMS = [512, 4096, 5120, 13824]
GROUP_SIZES = [512, 128, 64]
DTYPES = [torch.float8_e5m2, torch.float8_e4m3fn]
SEEDS = [123]

# 精度标准
RTOL = {torch.float32: 1e-5, torch.float16: 1e-3}
ATOL = {torch.float32: 1e-5, torch.float16: 1e-3}

# 性能测试标准
PERFORMANCE_THRESHOLD = 0.9  # 0.9 * AscendC
WARMUP = 0
ITER = 1


def torch_per_token_group_quant_fp8(x, group_size, dtype, eps=1e-10):
    assert x.shape[-1] % group_size == 0, (
        "the last dimension of `x` must " "be divisible by `group_size`"
    )
    assert x.is_contiguous(), "`x` is not contiguous"

    finfo = torch.finfo(dtype)
    fp8_min = finfo.min
    fp8_max = finfo.max
    # aclnn不支持float8的计算,先转为float32计算，计算完成转为dtype
    x_ = x.reshape(x.numel() // group_size, group_size)
    amax = x_.abs().max(dim=-1, keepdim=True)[0].clamp(min=eps)
    x_s = amax / fp8_max
    x_q = (x_ / x_s).clamp(min=fp8_min, max=fp8_max)
    # 计算完成转为float8的dtype
    x_q = x_q.to(dtype).reshape(x.shape)
    # x_s triton算子报错，当前先用float32
    x_s = x_s.reshape(x.shape[:-1] + (x.shape[-1] // group_size,))

    return x_q, x_s


torch_compiled_func = torch.compile(torch_per_token_group_quant_fp8, fullgraph=True)


def run_example(num_tokens, dim, group_size, dtype, seed):
    print("=" * 50)
    print(f"测试1：标准示例{num_tokens}-{dim}-{group_size}-{dtype}")
    print("=" * 50)

    torch.manual_seed(seed)
    shape = (num_tokens, dim)
    in_type = torch.float32
    x = torch.rand(shape, device=DEVICE, dtype=in_type)
    torch_xq, torch_xs = torch_per_token_group_quant_fp8(x, group_size, dtype)
    triton_xq, triton_xs = triton_per_token_group_quant_fp8(x, group_size, dtype)

    torch_npu.npu.synchronize()

    pred = triton_xs
    gnd = torch_xs
    threshold = RTOL[in_type]

    abs_diff = torch.abs(pred - gnd)
    # 生成误差超过阈值的掩码
    mask = abs_diff > threshold
    if mask.any():
        # 获取不满足条件的坐标、预测值、真值、误差
        idx = torch.nonzero(mask)
        bad_pred = pred[mask]
        bad_gnd = gnd[mask]
        bad_diff = abs_diff[mask]
        print(f"找到 {len(bad_pred)} 处误差超过 {threshold}:")
        for coords, p, g, d in zip(idx, bad_pred, bad_gnd, bad_diff):
            print(
                f"坐标{coords.tolist()}, pred={p.item():.6f}, gnd={g.item():.6f}, diff={d.item():.6f}"
            )
    else:
        print(f"所有元素误差均小于阈值{RTOL[in_type]}")

    # 预期结果
    print(
        "\n quant匹配预期：",
        torch.allclose(
            triton_xq.to(in_type),
            torch_xq.to(in_type),
            rtol=RTOL[in_type],
            atol=ATOL[in_type],
        ),
    )
    print(
        "\n scale匹配预期：",
        torch.allclose(
            triton_xs.to(in_type),
            torch_xs.to(in_type),
            rtol=RTOL[in_type],
            atol=ATOL[in_type],
        ),
    )


# ====================== 函数3：pytest 精度测试 ======================
test_cases = product(NUM_TOKENS, DIMS, GROUP_SIZES, DTYPES, SEEDS)


@pytest.mark.parametrize(
    "num_tokens, dim, group_size, dtype, seed",
    test_cases,
)
def test_accuracy_triton_per_token_group_quant_fp8(
    num_tokens, dim, group_size, dtype, seed
):
    run_example(num_tokens, dim, group_size, dtype, seed)


def benchmark_perf(num_tokens, ndim, group_size, dtype, use_autotune, provider):
    shape = (num_tokens, ndim)
    x = torch.rand(shape, dtype=torch.float32).to(DEVICE)

    if provider == "torch":
        ms = triton.testing.do_bench(
            lambda: torch_per_token_group_quant_fp8(x, group_size, dtype)
        )
    if provider == "torch_compile":
        ms = triton.testing.do_bench(lambda: torch_compiled_func(x, group_size, dtype))
    if provider == "triton":
        if use_autotune:
            ms = triton.testing.do_bench(
                lambda: triton_per_token_group_quant_fp8(
                    x, group_size, dtype, use_autotune=use_autotune
                )
            )
            if use_autotune:
                shape = (num_tokens, ndim // group_size, group_size)
                print_autotune(_per_token_group_quant_fp8_autotune, shape)

        else:
            ms = triton.testing.do_bench(
                lambda: triton_per_token_group_quant_fp8(x, group_size, dtype)
            )

    return ms


configs = []
for _num, _dim in [[2050, 13824], [500, 5120], [7, 512]]:
    for _group_size in GROUP_SIZES:
        for _dtype in DTYPES:
            configs.append(
                triton.testing.Benchmark(
                    x_names=["use_autotune"],
                    x_vals=[True, False],
                    line_arg="provider",
                    line_vals=["torch", "triton"],
                    line_names=["torch", "triton"],
                    styles=[("red", "-"), ("yellow", "-")],
                    ylabel="runtime(ms)",
                    plot_name=f"per_token_group_quant_fp8-{_num}-{_dim}-{_group_size}-{_dtype}",
                    args={
                        "num_tokens": _num,
                        "ndim": _dim,
                        "dtype": _dtype,
                        "group_size": _group_size,
                    },
                )
            )


@triton.testing.perf_report(configs)
def do_bench_perf(num_tokens, ndim, group_size, dtype, use_autotune, provider):
    return benchmark_perf(num_tokens, ndim, group_size, dtype, use_autotune, provider)


def run_perf_testcase(caseId, perfMod, dtype_id, use_autotune):
    """性能测试函数"""
    """caseId: 0: large, 1: middle, 2: small"""
    """perfMode: bit0: run triton, bit1: run torch """
    assert (
        caseId == 0 or caseId == 1 or caseId == 2
    ), "Error input caseId={}, expect in [0, 1, 2]".format(caseId)

    # 性能测试使用最大矩阵，最能体现性能
    MKN_LIST = [[2050, 13824], [500, 5120], [7, 512]]
    num_tokens, ndim = MKN_LIST[caseId]  # caseId: 0: large, 1: middle, 2: small
    dtype = DTYPES[dtype_id]
    group_size = GROUP_SIZES[caseId]

    print("\n" + "=" * 60)
    print(
        " Triton per_token_group_quant_fp8 性能测试 caseId={} dtype={} use_autotune={}".format(
            caseId, dtype, use_autotune
        )
    )
    print("=" * 60)

    """perfMode: bit0: run triton, bit1: run torch"""

    # 测速
    t_torch = (
        benchmark_perf(num_tokens, ndim, group_size, dtype, use_autotune, "torch")
        if perfMod % 2 == 0
        else 0
    )

    t_triton = (
        benchmark_perf(num_tokens, ndim, group_size, dtype, use_autotune, "triton")
        if perfMod % 2
        else 1e-12
    )

    # 性能倍率
    ratio = t_torch / t_triton
    meet_standard = ratio >= PERFORMANCE_THRESHOLD

    # 输出
    print(
        f"[矩阵尺寸] NUM_TOKENS={num_tokens}, N_DIM={ndim}, group_size={group_size}， DTYPE={dtype}, use_autotune={use_autotune}"
    )
    print(f"[数据类型] {dtype}")
    print(f"[PyTorch]  平均耗时: {t_torch:>.3f} ms")
    print(f"[Triton]   平均耗时: {t_triton:>.3f} ms")
    print(f"[性能倍率] {ratio:.3f}x")
    print(f"[达标 0.9×AscendC] : {'✅ 满足' if meet_standard else '❌ 不满足'}")
    print("=" * 60 + "\n")


def print_autotune(autotune_kernel, shape):
    # ==========================
    # 🔥 打印最终选择 + 性能
    # ==========================
    best_conf = autotune_kernel.best_config
    best_time = autotune_kernel.bench_time

    print("\n==================================================")
    print("           🚀 AUTO TUNE 最终结果                 ")
    print("==================================================")
    print(f"Shape: shape={shape}")
    print(f"N    = {best_conf.kwargs['N']}")
    print(f"BLOCK_N    = {best_conf.kwargs['BLOCK_N']}")
    print(f"num_warps  = {best_conf.num_warps}")
    print(f"num_stages = {best_conf.num_stages}")
    print(f"Best time  = {best_time:.4f} ms")
    print("==================================================\n")


if __name__ == "__main__":
    # 不输入参数, do_bench跑指定切块的性能
    if len(sys.argv) == 1:
        do_bench_perf.run(show_plots=True, print_data=True, save_path=".")

    # 运行精度用例
    if len(sys.argv) == 2:
        isRunAccu = int(sys.argv[1]) != 0
        if isRunAccu:
            for (
                num_tokens,
                dim,
                group_size,
                dtype,
                seed,
            ) in test_cases:
                run_example(num_tokens, dim, group_size, dtype, seed)

    # 指定BLOCK_M, BLOCK_N, BLOCK_K,运行性能测试和Profiling
    if len(sys.argv) == 5:
        caseId = int(sys.argv[1]) if len(sys.argv) >= 2 else 0
        perfMod = int(sys.argv[2]) if len(sys.argv) >= 3 else 3
        dtype_id = int(sys.argv[3]) if len(sys.argv) >= 4 else 0
        use_autotune = int(sys.argv[4]) if len(sys.argv) >= 5 else 0
        run_perf_testcase(caseId, perfMod, dtype_id, use_autotune)
