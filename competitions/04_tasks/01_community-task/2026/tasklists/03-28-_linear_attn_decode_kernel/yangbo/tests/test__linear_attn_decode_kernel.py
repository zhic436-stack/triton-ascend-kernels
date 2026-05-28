import sys
import os
import torch
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from kernel._linear_attn_decode_kernel import launch_linear_attn_decode_kernel


def linear_attn_decode_ref(q, k, v, slope_rate, slot_idx, kv_cache):
    B, H, D = q.shape
    q_f32 = q.float()
    k_f32 = k.float()
    v_f32 = v.float()
    cache_f32 = kv_cache.float()

    decay = torch.exp(-slope_rate.float())
    valid = slot_idx != -1
    idx = slot_idx.clamp(min=0).long()

    outer = k_f32.unsqueeze(-1) * v_f32.unsqueeze(-2)
    old = cache_f32[idx]
    new_state = outer + decay.view(1, H, 1, 1) * old

    output = torch.einsum("bhd,bhdm->bhm", q_f32, new_state)
    output = torch.where(valid.view(B, 1, 1), output, torch.zeros_like(output))

    updated_cache = cache_f32.clone()
    if valid.any():
        updated_cache[slot_idx[valid].long()] = new_state[valid]

    return output.to(v.dtype), updated_cache.to(kv_cache.dtype)


def linear_attn_decode_triton(q, k, v, slope_rate, slot_idx, kv_cache):
    B, H, D = q.shape
    output = torch.empty_like(v)

    input_data = {
        "q_ptr": q,
        "k_ptr": k,
        "v_ptr": v,
        "kv_cache_ptr": kv_cache,
        "slope_rate": slope_rate,
        "slot_idx": slot_idx,
        "output_ptr": output,
        "D": D,
        "qkv_b_stride": H * D,
        "qkv_h_stride": D,
        "cache_b_stride": H * D * D,
        "cache_h_stride": D * D,
        "cache_d0_stride": D,
        "cache_d1_stride": 1,
        "BLOCK_SIZE": D,
    }
    launch_linear_attn_decode_kernel(input_data)
    return output, kv_cache


@pytest.mark.parametrize(
    "B, H, D, slots, dtype",
    [
        pytest.param(1, 1, 32, 1, torch.float32, id="B1_H1_D32_S1_f32"),
        pytest.param(4, 8, 64, 4, torch.float32, id="B2_H4_D64_S4_f32"),
        pytest.param(2, 4, 64, 4, torch.float32, id="B2_H4_D64_S4_f32"),
        pytest.param(3, 2, 16, 4, torch.float16, id="B3_H2_D16_S4_f16"),
        pytest.param(1, 2, 128, 4, torch.float32, id="B1_H2_D128_S4_f32"),
        pytest.param(4, 8, 256, 8, torch.float16, id="B4_H8_D256_S8_f16"),
        pytest.param(2, 6, 200, 6, torch.float32, id="B2_H6_D200_S6_f32"),
    ],
)
def test_accuracy_linear_attn_decode(B, H, D, slots, dtype):
    device = "npu"
    torch.manual_seed(42)

    q = torch.randn(B, H, D, dtype=torch.float32, device=device)
    k = torch.randn(B, H, D, dtype=torch.float32, device=device)
    v = torch.randn(B, H, D, dtype=dtype, device=device)
    slope_rate = torch.rand(H, device=device) * 0.5 + 0.01
    slot_idx = torch.arange(B, device=device) % slots
    if slot_idx.eq(-1).all():
        slot_idx[0] = 0

    kv_cache = torch.randn(slots, H, D, D, dtype=dtype, device=device)

    ref_out, ref_cache = linear_attn_decode_ref(
        q.clone(),
        k.clone(),
        v.clone(),
        slope_rate.clone(),
        slot_idx.clone(),
        kv_cache.clone(),
    )
    tri_out, tri_cache = linear_attn_decode_triton(
        q.clone(),
        k.clone(),
        v.clone(),
        slope_rate.clone(),
        slot_idx.clone(),
        kv_cache.clone(),
    )

    if dtype == torch.float16:
        rtol, atol = 0.02, 0.02
    else:
        rtol, atol = 0.005, 0.005

    torch.testing.assert_close(ref_out, tri_out, rtol=rtol, atol=atol)
    torch.testing.assert_close(ref_cache, tri_cache, rtol=rtol, atol=atol)


if __name__ == "__main__":
    pass
