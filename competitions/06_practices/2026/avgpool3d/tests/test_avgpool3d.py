"""
AvgPool3D 精度 + 性能测试 (GPU / NPU 共用).

通过环境自动选择 device:
  - 优先 NPU: 能 import torch_npu 且 torch.npu.is_available()
  - 否则 GPU: torch.cuda.is_available()
  - 都没有: skip 全部测试

用法:
    cd pr
    pytest tests/test_avgpool3d.py -v                  # 精度
    pytest tests/test_avgpool3d.py -m perf -v -s       # 性能 (打印 ms / speedup)
"""

import pathlib
import sys

# 把 pr/ 加进 sys.path, 让 `from kernel.xxx` 不依赖 cwd
_PR_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_PR_ROOT) not in sys.path:
    sys.path.insert(0, str(_PR_ROOT))

import pytest
import torch
import torch.nn.functional as F

from kernel.avgpool3d import avg_pool3d_triton

try:
    import torch_npu

    _HAS_NPU = torch.npu.is_available()
except ImportError:
    _HAS_NPU = False

_HAS_CUDA = torch.cuda.is_available()

if _HAS_NPU:
    DEVICE = "npu"
elif _HAS_CUDA:
    DEVICE = "cuda"
else:
    DEVICE = None


# Schema fields: N, C, D, H, W, kernel, stride, padding
TEST_SHAPES = [
    # 2 的幂次, 从大到小
    (8, 64, 32, 128, 128, 3, 2, 1),
    (4, 32, 32, 128, 128, 3, 2, 1),
    (4, 16, 16, 64, 64, 3, 2, 1),
    (2, 16, 16, 64, 64, 2, 2, 0),
    (2, 8, 8, 32, 32, 3, 2, 1),
    (2, 3, 8, 16, 16, 2, 2, 0),
    (1, 3, 4, 8, 8, 2, 2, 0),
    # 非 2 的幂次, 测 tile 尾部 mask + 非对齐 stride
    (3, 17, 11, 37, 53, 3, 2, 1),
    (2, 7, 13, 45, 79, 3, 1, 1),
    (5, 13, 9, 50, 50, 2, 2, 0),
    (1, 11, 7, 23, 41, 3, 2, 1),
    (2, 5, 15, 33, 33, 3, 3, 0),
]


def avg_pool3d_torch(x, kernel_size, stride=None, padding=0):
    """Reference: torch.nn.functional.avg_pool3d."""
    if isinstance(kernel_size, int):
        kernel_size = (kernel_size,) * 3
    if stride is None:
        stride = kernel_size
    elif isinstance(stride, int):
        stride = (stride,) * 3
    if isinstance(padding, int):
        padding = (padding,) * 3
    return F.avg_pool3d(x, kernel_size, stride, padding)


@pytest.fixture(scope="session", autouse=True)
def _check_device():
    if DEVICE is None:
        pytest.skip("Neither NPU nor CUDA is available", allow_module_level=True)


def _sync():
    if DEVICE == "npu":
        torch.npu.synchronize()
    else:
        torch.cuda.synchronize()


def _event():
    if DEVICE == "npu":
        return torch.npu.Event(enable_timing=True)
    return torch.cuda.Event(enable_timing=True)


@pytest.mark.parametrize("N,C,D,H,W,K,S,P", TEST_SHAPES)
def test_accuracy(N, C, D, H, W, K, S, P):
    torch.manual_seed(42)
    x = torch.randn(N, C, D, H, W, dtype=torch.float32, device=DEVICE)
    out_ref = avg_pool3d_torch(x, K, S, P)
    out_triton = avg_pool3d_triton(x, K, S, P)
    torch.testing.assert_close(out_triton, out_ref, rtol=1e-4, atol=1e-5)


def _bench(fn, x, K, S, P, warmup=20, iters=100):
    """device-agnostic event 计时."""
    for _ in range(warmup):
        fn(x, K, S, P)
    _sync()

    start = _event()
    end = _event()
    start.record()
    for _ in range(iters):
        fn(x, K, S, P)
    end.record()
    _sync()
    return start.elapsed_time(end) / iters


@pytest.mark.perf
@pytest.mark.parametrize("N,C,D,H,W,K,S,P", TEST_SHAPES)
def test_performance(N, C, D, H, W, K, S, P, capsys):
    torch.manual_seed(42)
    x = torch.randn(N, C, D, H, W, dtype=torch.float32, device=DEVICE)

    t_torch = _bench(avg_pool3d_torch, x, K, S, P)
    t_triton = _bench(avg_pool3d_triton, x, K, S, P)
    speedup = t_torch / t_triton if t_triton > 0 else float("inf")

    with capsys.disabled():
        print(
            f"\n[{DEVICE}] ({N},{C},{D},{H},{W}) K={K} S={S} P={P}: "
            f"torch={t_torch:.4f}ms  triton={t_triton:.4f}ms  speedup={speedup:.2f}x"
        )
