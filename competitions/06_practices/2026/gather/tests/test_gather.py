# Copyright © 206 Huawei Technologies Co., Ltd.
import sys
from itertools import product
from pathlib import Path
import torch
import triton
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from kernel.gather import triton_gather as triton_gather_na
from kernel.gather_opt import triton_gather as triton_gather
from kernel.gather_opt import _triton_gather_autotune

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "npu"
    if torch.npu.is_available()
    else "cpu"
)
SHAPE_SIZE = [1, 2, 3, 4]
SHAPE_DIM_MIN = [2]
SHAPE_DIM_MAX = [150]
DTYPES = [torch.float32, torch.float16, torch.int8]
SEEDS = [123]
PERF_SHAPES = [[8, 16, 32, 5915], [16, 8, 600, 32], [64, 8, 16, 32]]
PERF_AXIS = [3, 2, 0]

# 精度标准
RTOL = {torch.float32: 1e-5, torch.float16: 1e-3}
ATOL = {torch.float32: 1e-5, torch.float16: 1e-3}

# 性能测试标准
PERFORMANCE_THRESHOLD = 0.9  # 0.9 * AscendC
WARMUP = 0
ITER = 1


def torch_gather(params: torch.Tensor, indices: torch.Tensor, axis=0, batch_dims=0):
    out = torch.index_select(params, axis, indices)
    return out


def run_example(shape, dtype, axis, seed):
    print("=" * 50)
    print("测试1：标准示例")
    print("=" * 50)

    torch.manual_seed(seed)
    indices_size = torch.randint(1, shape[axis], (1,), dtype=torch.int32).item()

    print(
        "====shape={}, axis={}, indices_size={}, dtype={}".format(
            shape, axis, indices_size, dtype
        )
    )
    params = gen_rand_tensor(shape, dtype).to(DEVICE)
    indices = torch.randint(0, shape[axis], (indices_size,), dtype=torch.int32).to(
        DEVICE
    )
    batch_dims = 0

    torch_out = torch_gather(params, indices, axis=axis, batch_dims=batch_dims)
    tri_out = triton_gather(params, indices, axis, batch_dims=0, block_size=512)

    # 预期结果
    print(
        "\n匹配预期：",
        torch_out,
        tri_out,
        torch.allclose(tri_out, torch_out),
    )


def gen_rand_tensor(shape, dtype):
    if dtype in [torch.float16, torch.float32, torch.bfloat16]:
        params = (
            torch.empty(shape, dtype=dtype).uniform_(-1.0, 1.0) * torch.finfo(dtype).max
        )
    elif dtype in [
        torch.int32,
        torch.uint32,
        torch.int16,
        torch.uint16,
        torch.int8,
        torch.uint8,
    ]:
        info = torch.iinfo(dtype)
        params = torch.randint(info.min, info.max, shape, dtype=dtype)
    else:
        raise TypeError("Invalid dtype {}".format(dtype))

    return params


# ====================== 函数3：pytest 精度测试 ======================
test_cases = product(SHAPE_SIZE, SHAPE_DIM_MIN, SHAPE_DIM_MAX, DTYPES, SEEDS)


@pytest.mark.parametrize(
    "shape_size, shape_min, shape_max, dtype, seed",
    test_cases,
)
def test_accuracy_triton_gather(shape_size, shape_min, shape_max, dtype, seed):
    shape = torch.randint(
        shape_min, shape_max, (shape_size,), dtype=torch.int32
    ).tolist()
    for axis in range(shape_size):
        run_example(shape, dtype, axis, seed)


def test_simple_case():
    # # case1
    shape = [2, 0]
    axis = 0
    run_example(shape, torch.int32, axis, 0)

    # # case2
    shape = [2, 1]
    axis = 1
    run_example(shape, torch.int32, axis, 0)

    # case3
    shape = [1, 1, 2]  # [105, 69, 2]
    axis = 2
    run_example(shape, torch.int32, axis, 0)


def benchmark_perf(shape, indices_size, axis, dtype, block_size, provider):
    torch.manual_seed(123)
    x = gen_rand_tensor(shape, dtype).to(DEVICE)
    indices = torch.randint(0, shape[axis], (indices_size,), dtype=torch.int32).to(
        DEVICE
    )

    USE_AUTOTUNE = block_size == 0

    if provider == "torch":
        ms = triton.testing.do_bench(lambda: torch_gather(x, indices, axis))
    if provider == "triton":
        if USE_AUTOTUNE:
            ms = triton.testing.do_bench(lambda: triton_gather(x, indices, axis))
        else:
            ms = triton.testing.do_bench(
                lambda: triton_gather(x, indices, axis, block_size=block_size)
            )

    return ms


configs = []
for _shape, _axis in zip(PERF_SHAPES, PERF_AXIS):
    for _dtype in DTYPES:
        configs.append(
            triton.testing.Benchmark(
                # argument names to use as an x-axis for the plot
                x_names=[
                    "block_size",
                ],
                x_vals=[
                    128,
                    256,
                    512,
                    1024,
                    2048,
                    4096,
                    131072,  # 不用block_size,自己计算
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
                plot_name=f"gther-{_shape[0]}-{_shape[1]}-{_shape[2]}-{_shape[3]}-{_axis}-{_dtype}",
                # name for the plot. Used also as a file name for saving the plot.
                args={
                    "shape": _shape,
                    "axis": _axis,
                    "dtype": _dtype,
                },
            )
        )


@triton.testing.perf_report(configs)
def do_bench_perf(shape, axis, dtype, block_size, provider):
    indices_size = shape[axis] // 3
    return benchmark_perf(shape, indices_size, axis, dtype, block_size, provider)


def run_perf_testcase(caseId, perfMod, block_size, dtype_id):
    """性能测试函数"""
    """caseId: 0: large, 1: middle, 2: small"""
    """perfMode: bit0: run triton, bit1: run torch """
    """block_size = 0: autotune """
    assert (
        caseId == 0 or caseId == 1 or caseId == 2
    ), "Error input caseId={}, expect in [0, 1, 2]".format(caseId)

    # 性能测试使用最大矩阵，最能体现性能
    shape = PERF_SHAPES[caseId]  # caseId: 0: large, 1: middle, 2: small
    axis = PERF_AXIS[caseId]
    indices_size = shape[axis] // 3
    dtype = DTYPES[dtype_id]

    print("\n" + "=" * 60)
    print(
        " Triton gather 性能测试 caseId={} BLOCK_SIZE={} dtype={}".format(
            caseId, block_size, dtype
        )
    )
    print("=" * 60)

    """perfMode: bit0: run triton, bit1: run torch"""
    # 测速
    t_torch = (
        benchmark_perf(shape, indices_size, axis, dtype, block_size, "torch")
        if (perfMod % 2) == 0
        else 0
    )

    t_triton = (
        benchmark_perf(shape, indices_size, axis, dtype, block_size, "triton")
        if perfMod % 2
        else 1e-12
    )

    # 性能倍率
    ratio = t_torch / t_triton
    meet_standard = ratio >= PERFORMANCE_THRESHOLD

    # 输出
    print(f"[矩阵尺寸] shape={shape}, axis={axis}, BLOCK_SIZE={block_size}, DTYPE={dtype}")
    print(f"[数据类型] {dtype}")
    print(f"[PyTorch]  平均耗时: {t_torch:>.3f} ms")
    print(f"[Triton]   平均耗时: {t_triton:>.3f} ms")
    print(f"[性能倍率] {ratio:.3f}x")
    print(f"[达标 0.9×AscendC] : {'✅ 满足' if meet_standard else '❌ 不满足'}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    # 不输入参数, do_bench跑指定切块的性能
    if len(sys.argv) == 1:
        do_bench_perf.run(show_plots=True, print_data=True, save_path=".")

    # 运行精度用例
    if len(sys.argv) == 2:
        isRunAccu = sys.argv[1] != 0
        if isRunAccu:
            for shape_size, shape_min, shape_max, dtype, seed in test_cases:
                shape = torch.randint(
                    shape_min, shape_max, (shape_size,), dtype=torch.int32
                ).tolist()
                for axis in range(shape_size):
                    run_example(shape, dtype, axis, seed)

    # 运行autotune
    if len(sys.argv) == 8:
        shape = (int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
        axis = int(sys.argv[5])
        indices_size = shape[axis]
        dtype = DTYPES[int(sys.argv[6])]
        block_size = int(sys.argv[7])
        ms = benchmark_perf(shape, indices_size, axis, dtype, block_size, "triton")
        # ==========================
        # 🔥 打印最终选择 + 性能
        # ==========================
        best_conf = _triton_gather_autotune.best_config
        best_time = _triton_gather_autotune.bench_time

        print("\n==================================================")
        print("           🚀 AUTO TUNE 最终结果                 ")
        print("==================================================")
        print(f"Shape: shape={shape}")
        print(f"BLOCK_SIZE    = {best_conf.kwargs['BLOCK_SIZE']}")
        print(f"num_warps  = {best_conf.num_warps}")
        print(f"num_stages = {best_conf.num_stages}")
        print(f"Best time  = {best_time:.4f} ms")
        print("==================================================\n")

    # 指定BLOCK_M, BLOCK_N, BLOCK_K,运行性能测试和Profiling
    if len(sys.argv) == 5:
        caseId = int(sys.argv[1]) if len(sys.argv) >= 2 else 0
        perfMod = int(sys.argv[2]) if len(sys.argv) >= 3 else 3
        block_size = int(sys.argv[3]) if len(sys.argv) >= 4 else 128
        dtype_id = int(sys.argv[4]) if len(sys.argv) >= 5 else 0
        run_perf_testcase(caseId, perfMod, block_size, dtype_id)
