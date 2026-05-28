import sys
import os
import torch
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from utils import Benchmark, OpType
from kernel._linear_attn_decode_kernel import launch_linear_attn_decode_kernel


def linear_attn_decode_ref(q, k, v, slope_rate, slot_idx, kv_cache):
    """全张量参考实现（无循环）"""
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
        pytest.param(1, 1, 64, 1, torch.float32, id="B1_H1_D64_S1_f32"),
        pytest.param(2, 4, 128, 4, torch.float32, id="B2_H4_D128_S4_f32"),
        pytest.param(4, 8, 64, 8, torch.float16, id="B4_H8_D64_S8_f16"),
        pytest.param(8, 16, 128, 16, torch.float16, id="B8_H16_D128_S16_f16"),
        pytest.param(1, 32, 80, 4, torch.float32, id="B1_H32_D80_S4_f32"),
    ],
)
@pytest.mark.xdist_group("benchmark")
def test_benchmark_linear_attn_decode(B, H, D, slots, dtype):
    device = "npu"
    torch.manual_seed(42)

    q = torch.randn(B, H, D, dtype=torch.float32, device=device)
    k = torch.randn(B, H, D, dtype=torch.float32, device=device)
    v = torch.randn(B, H, D, dtype=dtype, device=device)
    slope_rate = torch.rand(H, device=device) * 0.5 + 0.01
    slot_idx = torch.randint(0, slots, (B,), device=device)
    kv_cache = torch.randn(slots, H, D, D, dtype=dtype, device=device)

    def torch_op():
        _, _ = linear_attn_decode_ref(
            q.clone(),
            k.clone(),
            v.clone(),
            slope_rate.clone(),
            slot_idx.clone(),
            kv_cache.clone(),
        )

    def triton_op():
        _, _ = linear_attn_decode_triton(
            q.clone(),
            k.clone(),
            v.clone(),
            slope_rate.clone(),
            slot_idx.clone(),
            kv_cache.clone(),
        )

    benchmark = Benchmark(
        triton_op=triton_op,
        torch_op=torch_op,
        op_type=OpType.PURE_VECTOR,
    )
    benchmark.run()


if __name__ == "__main__":
    pass
