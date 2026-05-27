# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

import os
import sys
import pytest
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append("..")
from utils import Benchmark, OpType
from kernel._linear_attn_decode_kernel import launch_linear_attn_decode_kernel

BLOCK_SIZE = 64


# ====================== PyTorch 参考实现 ======================
def linear_attn_decode_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_cache: torch.Tensor,
    slope_rate: torch.Tensor,
    slot_idx: torch.Tensor,
):
    B, H, D = q.shape
    output = torch.zeros_like(q)
    kv_cache_copy = kv_cache.clone()

    for b in range(B):
        slot = slot_idx[b].item()
        if slot == -1:
            continue
        for h in range(H):
            q_h = q[b, h].float()
            k_h = k[b, h].float()
            v_h = v[b, h].float()
            s = slope_rate[h].float()
            exp_s = torch.exp(-s)

            kv_outer = torch.outer(k_h, v_h)
            kv_cache_copy[slot, h] = kv_outer + exp_s * kv_cache_copy[slot, h]
            output[b, h] = q_h @ kv_cache_copy[slot, h]
    return output, kv_cache_copy


# ====================== 测试用例 ======================
test_cases = [
    (1, 8, 64, 128, torch.float32),
    (4, 4, 32, 64, torch.float32),
    (3, 7, 73, 100, torch.float32),
    (2, 16, 128, 256, torch.float16),
    (1, 12, 128, 128, torch.float16),
    (8, 1, 64, 128, torch.float32),
]

params = []
for test in test_cases:
    test_id = f"B{test[0]}-H{test[1]}-D{test[2]}-slots{test[3]}-{test[4]}".replace(
        "torch.", ""
    )
    params.append(pytest.param(*test, id=test_id))


@pytest.mark.parametrize(("B", "H", "D", "cache_slots", "dtype"), params)
@pytest.mark.xdist_group("benchmark")
def test_benchmark_linear_attn_decode(
    B: int,
    H: int,
    D: int,
    cache_slots: int,
    dtype: torch.dtype,
):
    device = "npu"
    torch.manual_seed(42)

    # 构造输入
    q = torch.randn((B, H, D), dtype=torch.float32, device=device)
    k = torch.randn((B, H, D), dtype=torch.float32, device=device)
    v = torch.randn((B, H, D), dtype=dtype, device=device)
    kv_cache = torch.randn((cache_slots, H, D, D), dtype=torch.float32, device=device)
    slope_rate = torch.rand(H, dtype=torch.float32, device=device) + 0.1
    slot_idx = torch.randint(0, cache_slots, (B,), device=device)
    output = torch.zeros_like(q)

    # 构造输入参数字典
    input_data = {
        "q_ptr": q,
        "k_ptr": k,
        "v_ptr": v,
        "kv_cache_ptr": kv_cache,
        "slope_rate": slope_rate,
        "slot_idx": slot_idx,
        "output_ptr": output,
        "D": D,
        "qkv_b_stride": q.stride(0),
        "qkv_h_stride": q.stride(1),
        "cache_b_stride": kv_cache.stride(0),
        "cache_h_stride": kv_cache.stride(1),
        "cache_d0_stride": kv_cache.stride(2),
        "cache_d1_stride": kv_cache.stride(3),
        "BLOCK_SIZE": BLOCK_SIZE,
    }

    # ====================== 参考实现 ======================
    def torch_op():
        _, _ = linear_attn_decode_ref(
            q=q.clone(),
            k=k.clone(),
            v=v.clone(),
            kv_cache=kv_cache.clone(),
            slope_rate=slope_rate.clone(),
            slot_idx=slot_idx.clone(),
        )

    # ====================== Triton 算子 ======================
    def triton_op():
        launch_linear_attn_decode_kernel(input_data)

    # ====================== 统一 Benchmark ======================
    benchmark = Benchmark(
        triton_op=triton_op,
        torch_op=torch_op,
        op_type=OpType.PURE_VECTOR,
    )
    benchmark.run()


@pytest.mark.parametrize(
    ("B", "H", "D", "cache_slots", "dtype"),
    [
        (1, 8, 64, 128, torch.float32),
        (2, 16, 128, 256, torch.float16),
    ],
)
def test_linear_attn_decode_padding(
    B: int, H: int, D: int, cache_slots: int, dtype: torch.dtype
):
    device = "npu"
    q = torch.randn((B, H, D), dtype=dtype, device=device)
    k = torch.randn((B, H, D), dtype=dtype, device=device)
    v = torch.randn((B, H, D), dtype=dtype, device=device)
    kv_cache = torch.randn((cache_slots, H, D, D), dtype=dtype, device=device)
    slope_rate = torch.rand(H, dtype=torch.float32, device=device) + 0.1
    slot_idx = torch.randint(0, cache_slots, (B,), device=device)
    slot_idx[0] = -1
    output = torch.zeros_like(q)

    input_data = {
        "q_ptr": q,
        "k_ptr": k,
        "v_ptr": v,
        "kv_cache_ptr": kv_cache,
        "slope_rate": slope_rate,
        "slot_idx": slot_idx,
        "output_ptr": output,
        "D": D,
        "qkv_b_stride": q.stride(0),
        "qkv_h_stride": q.stride(1),
        "cache_b_stride": kv_cache.stride(0),
        "cache_h_stride": kv_cache.stride(1),
        "cache_d0_stride": kv_cache.stride(2),
        "cache_d1_stride": kv_cache.stride(3),
        "BLOCK_SIZE": BLOCK_SIZE,
    }
    launch_linear_attn_decode_kernel(input_data)

    assert torch.all(output[0] == 0.0), "Padding output should be zero"
    if B > 1:
        assert not torch.all(output[1:] == 0.0), "Real batch should compute"
    assert not torch.isnan(output).any()
    assert not torch.isinf(output).any()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
