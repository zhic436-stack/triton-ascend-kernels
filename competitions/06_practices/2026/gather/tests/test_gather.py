# Copyright © 206 Huawei Technologies Co., Ltd.
import sys
from itertools import product
from pathlib import Path
import torch
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from kernel.gather import triton_gather

SHAPE_SIZE = [1, 2, 3, 4]
SHAPE_DIM_MIN = [1]
SHAPE_DIM_MAX = [150]
DTYPES = [torch.float32, torch.float16, torch.int8]
SEEDS = [123]


def torch_gather(params: torch.Tensor, indices: torch.Tensor, axis=0, batch_dims=0):
    out = torch.index_select(params, axis, indices)
    return out


def run_example(params, indices, axis, batch_dims):
    print("=" * 50)
    print("测试1：标准示例")
    print("=" * 50)

    torch_out = torch_gather(params, indices, axis=axis, batch_dims=batch_dims)
    tri_out = triton_gather(params, indices, axis, batch_dims=0)

    # 预期结果
    print("\n匹配预期：", torch.allclose(tri_out.cpu(), torch_out))


@pytest.mark.parametrize(
    "shape_size, shape_min, shape_max, dtype, seed",
    product(SHAPE_SIZE, SHAPE_DIM_MIN, SHAPE_DIM_MAX, DTYPES, SEEDS),
)
def test_accuracy_triton_gather(shape_size, shape_min, shape_max, dtype, seed):
    torch.manual_seed(seed)
    shape = torch.randint(
        shape_min, shape_max, (shape_size,), dtype=torch.int32
    ).tolist()
    for axis in range(shape_size):
        indices_size = torch.randint(0, shape[axis], (1,), dtype=torch.int32).item()

        print(
            "====shape={}, axis={}, indices_size={}, dtype={}".format(
                shape, axis, indices_size, dtype
            )
        )

        if dtype in [torch.float16, torch.float32, torch.bfloat16]:
            params = (
                torch.empty(shape, dtype=dtype).uniform_(-1.0, 1.0)
                * torch.finfo(dtype).max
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

        indices = torch.randint(0, shape[axis], (indices_size,), dtype=torch.int32)

        batch_dims = 0

        run_example(params, indices, axis, batch_dims)


def test_simple_case():
    params = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=torch.float32)

    batch_dims = 0

    # case1
    indices = torch.tensor([2, 0], dtype=torch.int32)
    axis = 0
    run_example(params, indices, axis, batch_dims)

    # case2
    indices = torch.tensor([2, 1], dtype=torch.int32)
    axis = 1
    run_example(params, indices, axis, batch_dims)
