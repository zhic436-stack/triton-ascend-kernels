import sys
import os
import torch
import torch_npu
import triton
import pytest

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append("..")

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
    (16, 4, 128, False),
]


@pytest.mark.parametrize("num_tokens, num_heads, HEAD_SIZE, OUTPUT_LSE", test_cases)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_accuracy(num_tokens, num_heads, HEAD_SIZE, OUTPUT_LSE, dtype):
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

    ref_output, ref_output_lse = merge_attn_states_ref(
        output.clone(),
        output_lse.clone(),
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
    )

    input_dict = {
        "output": output,
        "output_lse": output_lse,
        "prefix_output": prefix_output,
        "prefix_lse": prefix_lse,
        "suffix_output": suffix_output,
        "suffix_lse": suffix_lse,
        "prefix_head_stride": prefix_head_stride,
        "output_head_stride": output_head_stride,
        "HEAD_SIZE": HEAD_SIZE,
        "PADDED_HEAD_SIZE": PADDED_HEAD_SIZE,
        "OUTPUT_LSE": OUTPUT_LSE,
        "NUM_HEADS": num_heads,
        "NUM_TOKENS": num_tokens,
        "num_tokens": num_tokens,
    }
    launch_merge_attn_states_kernel(input_dict)

    rtol = 1e-3 if dtype == torch.float16 else 1e-5
    atol = 1e-3 if dtype == torch.float16 else 1e-5
    torch.testing.assert_close(output, ref_output, rtol=rtol, atol=rtol)
    if OUTPUT_LSE:
        torch.testing.assert_close(output_lse, ref_output_lse, rtol=rtol, atol=rtol)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
