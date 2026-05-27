import sys
import os
import torch
import pytest

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append("..")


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


# ====================== 测试用例 ======================
test_cases = [
    (64, 64, 128, 130, 271, 2),
    (4, 4, 256, 49, 73, 4),
    (2, 16, 192, 128, 128, 3),
    (3, 7, 64, 64, 256, 2),
    (1, 12, 320, 64, 64, 5),
]


@pytest.mark.parametrize("b, h, n, d, e, NUM_BLOCK", test_cases)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_accuracy(b, h, n, d, e, NUM_BLOCK, dtype):
    device = "npu"
    torch.manual_seed(42)

    S = torch.rand(h, dtype=torch.float32, device=device) + 0.1
    KV = torch.randn(b * h * NUM_BLOCK * d * e, dtype=dtype, device=device)
    KV_HISTORY = torch.randn(b * h, d, e, dtype=dtype, device=device)
    BLOCK = n // NUM_BLOCK

    # 参考实现
    ref_kv, ref_hist = fwd_kv_reduce_ref(
        S, KV.clone(), KV_HISTORY.clone(), b, h, n, d, e, BLOCK, NUM_BLOCK
    )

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
        "D_FBLOCK": 64,
        "E_FBLOCK": 128,
    }
    launch_fwd_kv_reduce(input_dict)

    # 精度校验
    torch.testing.assert_close(KV, ref_kv, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(KV_HISTORY, ref_hist, rtol=1e-3, atol=1e-3)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
