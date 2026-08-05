import os
import sys
import pytest
import torch
import torch_npu
import triton

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append("..")
from utils import Benchmark, OpType
from kernel.merge_attn_states_kernel import launch_merge_attn_states_kernel


def merge_attn_states_ref(
    output,
    output_lse,
    prefix_output,
    prefix_lse,
    suffix_output,
    suffix_lse,
    num_tokens,
    num_heads,
    HEAD_SIZE,
    prefix_head_stride,
    output_head_stride,
    OUTPUT_LSE,
):
    device = prefix_output.device
    prefix_output_f = prefix_output.float()
    suffix_output_f = suffix_output.float()

    for token_idx in range(num_tokens):
        for head_idx in range(num_heads):
            p_lse = prefix_lse[head_idx * num_tokens + token_idx].float()
            s_lse = suffix_lse[head_idx * num_tokens + token_idx].float()

            if p_lse == float("inf"):
                p_lse = torch.tensor(float("-inf"), dtype=torch.float32, device=device)
            if s_lse == float("inf"):
                s_lse = torch.tensor(float("-inf"), dtype=torch.float32, device=device)

            max_lse = torch.maximum(p_lse, s_lse)
            p_se = torch.exp(p_lse - max_lse)
            s_se = torch.exp(s_lse - max_lse)
            out_se = p_se + s_se

            if OUTPUT_LSE:
                out_lse = torch.log(out_se) + max_lse
                output_lse[head_idx * num_tokens + token_idx] = out_lse.to(
                    output_lse.dtype
                )

            prefix_base = (
                token_idx * num_heads * prefix_head_stride
                + head_idx * prefix_head_stride
            )
            output_base = (
                token_idx * num_heads * output_head_stride
                + head_idx * output_head_stride
            )

            p_out = prefix_output_f[prefix_base : prefix_base + HEAD_SIZE]
            s_out = suffix_output_f[prefix_base : prefix_base + HEAD_SIZE]

            p_scale = p_se / out_se
            s_scale = s_se / out_se
            out = p_out * p_scale + s_out * s_scale

            output[output_base : output_base + HEAD_SIZE] = out.to(output.dtype)

    return output, output_lse


test_cases = [
    (4, 8, 64, True),
    (8, 16, 128, True),
    (2, 32, 64, True),
]

params = []
for Dtype in [torch.float32, torch.float16]:
    for test in test_cases:
        _num_tokens, _num_heads, _HEAD_SIZE, _OUTPUT_LSE = test
        test_id = f"T{_num_tokens}-H{_num_heads}-S{_HEAD_SIZE}-LSE{_OUTPUT_LSE}-{Dtype}".replace(
            "torch.", ""
        )
        params.append(pytest.param(*test, Dtype, id=test_id))


@pytest.mark.parametrize(
    ("num_tokens", "num_heads", "HEAD_SIZE", "OUTPUT_LSE", "dtype"), params
)
@pytest.mark.xdist_group("benchmark")
def test_benchmark_merge_attn_states_kernel(
    num_tokens: int,
    num_heads: int,
    HEAD_SIZE: int,
    OUTPUT_LSE: bool,
    dtype: torch.dtype,
):
    device = "npu"
    torch.manual_seed(42)

    PADDED_HEAD_SIZE = triton.next_power_of_2(HEAD_SIZE)
    prefix_head_stride = HEAD_SIZE
    output_head_stride = HEAD_SIZE

    prefix_output = torch.randn(
        num_tokens * num_heads * HEAD_SIZE, dtype=dtype, device=device
    )
    suffix_output = torch.randn(
        num_tokens * num_heads * HEAD_SIZE, dtype=dtype, device=device
    )
    output = torch.zeros(num_tokens * num_heads * HEAD_SIZE, dtype=dtype, device=device)
    prefix_lse = torch.randn(num_heads * num_tokens, dtype=torch.float32, device=device)
    suffix_lse = torch.randn(num_heads * num_tokens, dtype=torch.float32, device=device)
    output_lse = torch.zeros(num_heads * num_tokens, dtype=torch.float32, device=device)

    def torch_op():
        _, _ = merge_attn_states_ref(
            output.clone(),
            output_lse.clone(),
            prefix_output.clone(),
            prefix_lse.clone(),
            suffix_output.clone(),
            suffix_lse.clone(),
            num_tokens,
            num_heads,
            HEAD_SIZE,
            prefix_head_stride,
            output_head_stride,
            OUTPUT_LSE,
        )

    def triton_op():
        launch_merge_attn_states_kernel(
            {
                "output": output.clone(),
                "output_lse": output_lse.clone(),
                "prefix_output": prefix_output.clone(),
                "prefix_lse": prefix_lse.clone(),
                "suffix_output": suffix_output.clone(),
                "suffix_lse": suffix_lse.clone(),
                "prefix_head_stride": prefix_head_stride,
                "output_head_stride": output_head_stride,
                "HEAD_SIZE": HEAD_SIZE,
                "PADDED_HEAD_SIZE": PADDED_HEAD_SIZE,
                "OUTPUT_LSE": OUTPUT_LSE,
                "NUM_HEADS": num_heads,
                "NUM_TOKENS": num_tokens,
                "num_tokens": num_tokens,
            }
        )

    benchmark = Benchmark(
        triton_op=triton_op,
        torch_op=torch_op,
        op_type=OpType.PURE_VECTOR,
    )
    benchmark.run()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
