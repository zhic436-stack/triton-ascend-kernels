# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
import sys
import os
import torch
import pytest
import torch.nn.functional as F

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append("..")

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


# ====================== 精度测试======================
test_cases = [
    (1, 8, 64, 128, torch.float32),
    (4, 4, 32, 64, torch.float32),
    (3, 7, 73, 100, torch.float32),
    (2, 16, 128, 256, torch.float16),
    (1, 12, 128, 128, torch.float16),
    (8, 1, 64, 128, torch.float32),
    (2, 8, 128, 256, torch.float16),
    (4, 8, 64, 128, torch.float32),
]


params = []
for case in test_cases:
    b_val, h_val, d_val, slots_val, dt_val = case
    test_id = f"B{b_val}-H{h_val}-D{d_val}-cache_slots{slots_val}-{dt_val}".replace(
        "torch.", ""
    )
    params.append(pytest.param(*case, id=test_id))


@pytest.mark.parametrize(
    ("B", "H", "D", "cache_slots", "dtype"),
    params,
)
def test_accuracy_linear_attn_decode(
    B: int,
    H: int,
    D: int,
    cache_slots: int,
    dtype: torch.dtype,
):
    device = "npu"
    torch.manual_seed(42)

    q = torch.randn(B, H, D, dtype=torch.float32, device=device)
    k = torch.randn(B, H, D, dtype=torch.float32, device=device)
    v = torch.randn(B, H, D, dtype=dtype, device=device)
    kv_cache = torch.randn(cache_slots, H, D, D, dtype=torch.float32, device=device)
    slope_rate = torch.rand(H, dtype=torch.float32, device=device) + 0.1
    slot_idx = torch.randint(0, cache_slots, (B,), device=device)
    output_tri = torch.zeros_like(q)

    # 构造 triton 输入
    input_data = {
        "q_ptr": q,
        "k_ptr": k,
        "v_ptr": v,
        "kv_cache_ptr": kv_cache,
        "slope_rate": slope_rate,
        "slot_idx": slot_idx,
        "output_ptr": output_tri,
        "D": D,
        "qkv_b_stride": q.stride(0),
        "qkv_h_stride": q.stride(1),
        "cache_b_stride": kv_cache.stride(0),
        "cache_h_stride": kv_cache.stride(1),
        "cache_d0_stride": kv_cache.stride(2),
        "cache_d1_stride": kv_cache.stride(3),
        "BLOCK_SIZE": BLOCK_SIZE,
    }

    # ====================== 参考 & 算子运行 ======================
    ref_out, ref_kv = linear_attn_decode_ref(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        kv_cache=kv_cache.clone(),
        slope_rate=slope_rate.clone(),
        slot_idx=slot_idx.clone(),
    )
    launch_linear_attn_decode_kernel(input_data)

    # ====================== 精度对齐校验======================
    torch.testing.assert_close(ref_out, output_tri, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(ref_kv, kv_cache, rtol=1e-3, atol=1e-3)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
