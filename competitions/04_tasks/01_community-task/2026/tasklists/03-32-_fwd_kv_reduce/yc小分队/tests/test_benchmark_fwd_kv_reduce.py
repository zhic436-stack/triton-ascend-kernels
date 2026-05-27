import os
import sys
import pytest
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append("..")
from utils import Benchmark, OpType
from kernel._fwd_kv_reduce import launch_fwd_kv_reduce


# ====================== PyTorch 参考实现 ======================
def fwd_kv_reduce_ref(S, KV, KV_HISTORY, b, h, n, d, e, BLOCK, NUM_BLOCK):
    BH = b * h
    KV_copy = KV.clone().view(BH, NUM_BLOCK, d, e)
    KV_HISTORY_copy = KV_HISTORY.clone()

    for off_bh in range(BH):
        off_h = off_bh % h
        s = S[off_h].float()
        block_decay = torch.exp(-s * BLOCK).float()
        k = n // BLOCK
        kv_acc = KV_HISTORY_copy[off_bh].float()

        for i in range(k):
            kv_cur = KV_copy[off_bh, i].float()
            new_acc = block_decay * kv_acc + kv_cur
            KV_copy[off_bh, i] = kv_acc.to(KV_copy.dtype)
            kv_acc = new_acc

        for i in range(k, NUM_BLOCK):
            kv_cur = KV_copy[off_bh, i].float()
            new_acc = block_decay * kv_acc + kv_cur
            KV_copy[off_bh, i] = kv_acc.to(KV_copy.dtype)
            kv_acc = new_acc

        KV_HISTORY_copy[off_bh] = kv_acc.to(KV_HISTORY_copy.dtype)

    return KV_copy.view(-1), KV_HISTORY_copy


# ====================== 测试用例配置 ======================
test_cases = [
    (1, 8, 128, 64, 64, 2),
    (4, 4, 256, 32, 32, 4),
    (2, 16, 192, 128, 128, 3),
    (3, 7, 64, 64, 256, 2),
    (1, 12, 320, 64, 64, 5),
]

params = []
for Dtype in [torch.float32, torch.float16]:
    for test in test_cases:
        batch_size, head, seq_len, dim_d, dim_e, num_block = test
        test_id = f"B{batch_size}-H{head}-N{seq_len}-D{dim_d}-E{dim_e}-NB{num_block}-{Dtype}".replace(
            "torch.", ""
        )
        params.append(pytest.param(*test, Dtype, id=test_id))


# ====================== 性能测试函数 ======================
@pytest.mark.parametrize(("b", "h", "n", "d", "e", "NUM_BLOCK", "dtype"), params)
@pytest.mark.xdist_group("benchmark")
def test_benchmark_fwd_kv_reduce(
    b: int, h: int, n: int, d: int, e: int, NUM_BLOCK: int, dtype: torch.dtype
):
    device = "npu"
    torch.manual_seed(42)

    # 计算分块大小
    BLOCK = n // NUM_BLOCK
    D_FBLOCK = 64
    E_FBLOCK = 128

    # 构造输入张量
    S = torch.rand(h, dtype=torch.float32, device=device) + 0.1
    KV = torch.randn(b * h * NUM_BLOCK * d * e, dtype=dtype, device=device)
    KV_HISTORY = torch.randn(b * h, d, e, dtype=dtype, device=device)

    # 构造输入参数字典
    input_dict = {
        "S": S,
        "KV": KV,
        "KV_HISTORY": KV_HISTORY,
        "b": b,
        "h": h,
        "n": n,
        "d": d,
        "e": e,
        "BLOCK": BLOCK,
        "NUM_BLOCK": NUM_BLOCK,
        "D_FBLOCK": D_FBLOCK,
        "E_FBLOCK": E_FBLOCK,
    }

    # ====================== 定义待测试的算子函数 ======================
    def torch_op():
        _, _ = fwd_kv_reduce_ref(
            S=S.clone(),
            KV=KV.clone(),
            KV_HISTORY=KV_HISTORY.clone(),
            b=b,
            h=h,
            n=n,
            d=d,
            e=e,
            BLOCK=BLOCK,
            NUM_BLOCK=NUM_BLOCK,
        )

    def triton_op():

        launch_fwd_kv_reduce(
            {
                "S": S.clone(),
                "KV": KV.clone(),
                "KV_HISTORY": KV_HISTORY.clone(),
                "b": b,
                "h": h,
                "n": n,
                "d": d,
                "e": e,
                "BLOCK": BLOCK,
                "NUM_BLOCK": NUM_BLOCK,
                "D_FBLOCK": D_FBLOCK,
                "E_FBLOCK": E_FBLOCK,
            }
        )

    # ====================== 统一Benchmark执行 ======================
    benchmark = Benchmark(
        triton_op=triton_op,
        torch_op=torch_op,
        op_type=OpType.PURE_VECTOR,
    )
    benchmark.run()


# ====================== 主函数 ======================
if __name__ == "__main__":

    pytest.main([__file__, "-v"])
