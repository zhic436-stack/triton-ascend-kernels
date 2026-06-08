import os
import sys
import pytest
import torch
import torch_npu

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append("..")
from utils import Benchmark, OpType
from kernel._fwd_kernel_stage2 import launch_fwd_kernel_stage2


def fwd_kernel_stage2_ref(
    Mid_O,
    Out,
    lse,
    B_Seqlen,
    batch,
    num_heads,
    NUM_KV_SPLITS,
    Lv,
    stride_mid_ob,
    stride_mid_oh,
    stride_mid_os,
    stride_obs,
    stride_oh,
    stride_lse_bs,
):
    device = Mid_O.device
    Mid_O_f = Mid_O.float()

    for cur_batch in range(batch):
        cur_batch_seq_len = B_Seqlen[cur_batch].item()
        for cur_head in range(num_heads):
            e_sum = torch.tensor(0.0, dtype=torch.float32, device=device)
            e_max = torch.tensor(float("-inf"), dtype=torch.float32, device=device)
            acc = torch.zeros(Lv, dtype=torch.float32, device=device)

            base_offs = cur_batch * stride_mid_ob + cur_head * stride_mid_oh
            kv_len_per_split = (cur_batch_seq_len + NUM_KV_SPLITS - 1) // NUM_KV_SPLITS

            for split_kv_id in range(NUM_KV_SPLITS):
                split_kv_start = kv_len_per_split * split_kv_id
                split_kv_end = min(split_kv_start + kv_len_per_split, cur_batch_seq_len)

                if split_kv_end > split_kv_start:
                    offs_v = base_offs + split_kv_id * stride_mid_os
                    end_v = offs_v + Lv
                    tv = Mid_O_f[offs_v:end_v]
                    offs_logic = base_offs + Lv + split_kv_id * stride_mid_os
                    tlogic = Mid_O_f[offs_logic]

                    n_e_max = torch.maximum(tlogic, e_max)
                    re_scale = torch.exp(e_max - n_e_max)
                    exp_logic = torch.exp(tlogic - n_e_max)

                    acc = acc * re_scale + exp_logic * tv
                    e_sum = e_sum * re_scale + exp_logic
                    e_max = n_e_max

            o_offs = cur_batch * stride_obs + cur_head * stride_oh
            o_end = o_offs + Lv
            Out[o_offs:o_end] = (acc / e_sum).to(Out.dtype)
            lse[cur_batch * stride_lse_bs + cur_head] = (e_max + torch.log(e_sum)).to(
                lse.dtype
            )

    return Out, lse


test_cases = [
    (2, 4, 3, 64),
    (4, 8, 4, 128),
    (1, 16, 8, 64),
]

params = []
for Dtype in [torch.float32, torch.float16]:
    for test in test_cases:
        _batch, _num_heads, _NUM_KV_SPLITS, _Lv = test
        test_id = f"B{_batch}-H{_num_heads}-S{_NUM_KV_SPLITS}-Lv{_Lv}-{Dtype}".replace(
            "torch.", ""
        )
        params.append(pytest.param(*test, Dtype, id=test_id))


@pytest.mark.parametrize(("batch", "num_heads", "NUM_KV_SPLITS", "Lv", "dtype"), params)
@pytest.mark.xdist_group("benchmark")
def test_benchmark_fwd_kernel_stage2(
    batch: int, num_heads: int, NUM_KV_SPLITS: int, Lv: int, dtype: torch.dtype
):
    device = "npu"
    torch.manual_seed(42)

    BLOCK_DV = 1
    while BLOCK_DV < Lv:
        BLOCK_DV *= 2

    stride_mid_os = Lv + 1
    stride_mid_oh = NUM_KV_SPLITS * stride_mid_os
    stride_mid_ob = num_heads * stride_mid_oh
    stride_oh = Lv
    stride_obs = num_heads * stride_oh
    stride_lse_bs = num_heads

    Mid_O = torch.randn(
        batch * num_heads * NUM_KV_SPLITS * (Lv + 1), dtype=dtype, device=device
    )
    Out = torch.zeros(batch * num_heads * Lv, dtype=dtype, device=device)
    lse = torch.zeros(batch * num_heads, dtype=dtype, device=device)
    B_Seqlen = torch.randint(1, 128, (batch,), dtype=torch.int32, device=device)

    def torch_op():
        _, _ = fwd_kernel_stage2_ref(
            Mid_O.clone(),
            Out.clone(),
            lse.clone(),
            B_Seqlen.clone(),
            batch,
            num_heads,
            NUM_KV_SPLITS,
            Lv,
            stride_mid_ob,
            stride_mid_oh,
            stride_mid_os,
            stride_obs,
            stride_oh,
            stride_lse_bs,
        )

    def triton_op():
        launch_fwd_kernel_stage2(
            {
                "Mid_O": Mid_O.clone(),
                "Out": Out.clone(),
                "lse": lse.clone(),
                "B_Seqlen": B_Seqlen.clone(),
                "stride_mid_ob": stride_mid_ob,
                "stride_mid_oh": stride_mid_oh,
                "stride_mid_os": stride_mid_os,
                "stride_obs": stride_obs,
                "stride_oh": stride_oh,
                "stride_lse_bs": stride_lse_bs,
                "NUM_KV_SPLITS": NUM_KV_SPLITS,
                "BLOCK_DV": BLOCK_DV,
                "Lv": Lv,
                "NUM_HEADS": num_heads,
                "batch": batch,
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
