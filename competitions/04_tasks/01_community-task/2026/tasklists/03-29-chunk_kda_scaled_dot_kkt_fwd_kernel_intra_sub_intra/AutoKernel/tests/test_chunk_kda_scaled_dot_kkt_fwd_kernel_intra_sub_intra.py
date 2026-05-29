import sys

import pytest
import torch
import triton
import triton.language as tl

sys.path.append("..")
from test_common import (
    convert_tensor_with_device_type,
    profiling_test,
    validate_cmp,
    cal_precision,
    compare_data_precision,
)


@triton.jit(do_not_specialize=["T"])
def chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra(
    q,
    k,
    g,
    beta,
    A,
    Aqk,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t, i_i_raw, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)

    NI: tl.constexpr = BT // BC
    MERGE: tl.constexpr = 2
    HALF_NI: tl.constexpr = NI // MERGE

    if i_i_raw >= HALF_NI:
        return

    i_b = i_bh // H
    i_h = i_bh % H

    if IS_VARLEN:
        i_n, i_t = (
            tl.load(chunk_indices + i_t * 2).to(tl.int32),
            tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32),
        )
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        T = eos - bos
    else:
        bos = i_b * T

    HK: tl.constexpr = H * K
    HBT: tl.constexpr = H * BT
    BC_HK: tl.constexpr = BC * H * K

    off_bc = tl.arange(0, BC)
    off_bk = tl.arange(0, BK)
    off_bc_f = off_bc.to(tl.float32)
    mask_gt = tl.where(off_bc_f[:, None] > off_bc_f[None, :], 1.0, 0.0)
    mask_ge_s = tl.where(off_bc_f[:, None] >= off_bc_f[None, :], scale, 0.0)

    mask_bk = off_bk < K

    in_base = (bos * H + i_h) * K
    out_base = bos * HBT + i_h * BT
    row_start_0 = i_t * BT + i_i_raw * MERGE * BC
    off_rows_0 = row_start_0 + off_bc

    ptrs_in_base = in_base + off_rows_0[:, None] * HK + off_bk[None, :]

    for sub in tl.range(MERGE, num_stages=2):
        mask_row = (off_rows_0 + sub * BC) < T
        mask_in = mask_row[:, None] & mask_bk[None, :]

        ptrs_in = ptrs_in_base + sub * BC_HK
        b_q = tl.load(q + ptrs_in, mask=mask_in, other=0.0)
        b_k = tl.load(k + ptrs_in, mask=mask_in, other=0.0)
        b_g = tl.load(g + ptrs_in, mask=mask_in, other=0.0)

        beta_contig_base = (bos + row_start_0 + sub * BC) * H
        mask_beta = (row_start_0 + sub * BC + tl.arange(0, BC * H) // H) < T
        b_beta_block = tl.load(
            beta + beta_contig_base + tl.arange(0, BC * H), mask=mask_beta, other=0.0
        )
        b_beta = tl.gather(b_beta_block, off_bc * H + i_h, axis=0)

        b_exp_g = tl.exp(b_g)
        b_kl = b_k * b_beta[:, None] * b_exp_g
        b_kr = b_k / b_exp_g
        b_ql = b_q * b_exp_g

        b_kr_3d = b_kr[None, :, :]
        b_A = tl.sum(b_kl[:, None, :] * b_kr_3d, axis=2)
        b_Aqk = tl.sum(b_ql[:, None, :] * b_kr_3d, axis=2)

        b_A = b_A * mask_gt
        b_Aqk = b_Aqk * mask_ge_s

        i_i = i_i_raw * MERGE + sub
        ptrs_out = (
            out_base
            + (off_rows_0 + sub * BC)[:, None] * HBT
            + (i_i * BC + off_bc[None, :])
        )
        mask_out = mask_row[:, None] & (off_bc[None, :] >= 0)
        tl.store(A + ptrs_out, b_A, mask=mask_out)
        tl.store(Aqk + ptrs_out, b_Aqk, mask=mask_out)


def fn_triton(data, input_data):
    chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra[data["grid"]](**input_data)
    return


def _add_is_varlen(input_data):
    if "IS_VARLEN" not in input_data:
        input_data["IS_VARLEN"] = input_data.get("cu_seqlens") is not None
    return input_data


def compute_grid(B, T, H, BT, BC):
    num_chunks = T // BT
    NI = BT // BC
    return (num_chunks, NI, B * H)


def reference_impl(q, k, g, beta, scale, B, T, H, K, BT, BC):
    A_ref = torch.zeros(B, T, H, BT, dtype=torch.float64)
    Aqk_ref = torch.zeros(B, T, H, BT, dtype=torch.float64)
    q64 = q.double()
    k64 = k.double()
    g64 = g.double()
    beta64 = beta.double()

    NI = BT // BC
    MERGE = 2
    HALF_NI = NI // MERGE
    num_chunks = T // BT

    for b_idx in range(B):
        for h_idx in range(H):
            for i_t in range(num_chunks):
                for i_i_raw in range(HALF_NI):
                    for sub in range(MERGE):
                        i_i = i_i_raw * MERGE + sub
                        row_start = i_t * BT + i_i * BC

                        # fmt: off
                        qb = q64[b_idx, row_start:row_start + BC, h_idx, :]
                        kb = k64[b_idx, row_start:row_start + BC, h_idx, :]
                        gb = g64[b_idx, row_start:row_start + BC, h_idx, :]
                        bb = beta64[b_idx, row_start:row_start + BC, h_idx]
                        # fmt: on

                        exp_g = torch.exp(gb)
                        kl = kb * bb[:, None] * exp_g
                        kr = kb / exp_g
                        ql = qb * exp_g

                        A_blk = kl @ kr.T
                        mask_gt = torch.tril(
                            torch.ones(BC, BC, dtype=torch.float64), diagonal=-1
                        )
                        A_blk = A_blk * mask_gt

                        Aqk_blk = (ql @ kr.T) * scale
                        mask_ge = torch.tril(
                            torch.ones(BC, BC, dtype=torch.float64), diagonal=0
                        )
                        Aqk_blk = Aqk_blk * mask_ge

                        col_start = i_i * BC
                        # fmt: off
                        A_ref[b_idx, row_start:row_start + BC, h_idx, col_start:col_start + BC] = A_blk
                        Aqk_ref[b_idx, row_start:row_start + BC, h_idx, col_start:col_start + BC] = Aqk_blk
                        # fmt: on

    return A_ref, Aqk_ref


GENERALIZED_CONFIGS = [
    dict(B=2, T=128, H=4, K=64, BT=64, BC=16, BK=64, scale=0.125),
    dict(B=1, T=64, H=2, K=32, BT=32, BC=16, BK=32, scale=0.25),
    dict(B=4, T=256, H=8, K=64, BT=64, BC=16, BK=64, scale=0.0625),
    dict(B=1, T=128, H=1, K=64, BT=64, BC=16, BK=64, scale=0.1),
    dict(B=2, T=64, H=4, K=64, BT=64, BC=16, BK=64, scale=0.5),
    dict(B=1, T=128, H=2, K=64, BT=64, BC=16, BK=64, scale=0.125),
    dict(B=3, T=192, H=4, K=32, BT=64, BC=16, BK=32, scale=0.2),
    dict(B=2, T=256, H=2, K=64, BT=64, BC=16, BK=64, scale=1.0),
]


def test_generalized(config, atol=1e-3, rtol=1e-3):
    B, T, H, K = config["B"], config["T"], config["H"], config["K"]
    BT, BC, BK = config["BT"], config["BC"], config["BK"]
    scale = config["scale"]

    torch.manual_seed(42)
    q = torch.randn(B, T, H, K, dtype=torch.float32)
    k = torch.randn(B, T, H, K, dtype=torch.float32)
    g = torch.randn(B, T, H, K, dtype=torch.float32) * 0.1
    beta = torch.randn(B, T, H, dtype=torch.float32) * 0.5

    A_ref, Aqk_ref = reference_impl(q, k, g, beta, scale, B, T, H, K, BT, BC)

    grid = compute_grid(B, T, H, BT, BC)
    q_npu = q.npu()
    k_npu = k.npu()
    g_npu = g.npu()
    beta_npu = beta.npu()
    A_npu = torch.zeros(B, T, H, BT, dtype=torch.float32).npu()
    Aqk_npu = torch.zeros(B, T, H, BT, dtype=torch.float32).npu()

    chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra[grid](
        q_npu,
        k_npu,
        g_npu,
        beta_npu,
        A_npu,
        Aqk_npu,
        scale,
        None,
        None,
        T,
        H=H,
        K=K,
        BT=BT,
        BC=BC,
        BK=BK,
        IS_VARLEN=False,
    )

    A_out = A_npu.cpu().double()
    Aqk_out = Aqk_npu.cpu().double()

    a_close = torch.allclose(A_out, A_ref, atol=atol, rtol=rtol)
    aqk_close = torch.allclose(Aqk_out, Aqk_ref, atol=atol, rtol=rtol)

    a_max_err = (A_out - A_ref).abs().max().item()
    aqk_max_err = (Aqk_out - Aqk_ref).abs().max().item()

    tag = f"B={B}, T={T}, H={H}, K={K}, BT={BT}, BC={BC}, grid={grid}"
    print(f"[{tag}] A max_err={a_max_err:.6e}, Aqk max_err={aqk_max_err:.6e}")

    if not a_close:
        pytest.fail(f"[{tag}] A 精度不达标: max_err={a_max_err:.6e}")
    if not aqk_close:
        pytest.fail(f"[{tag}] Aqk 精度不达标: max_err={aqk_max_err:.6e}")
    print(f"[{tag}] pass")


def test_context_fwd_kernel(ptfile_path):
    try:
        data = torch.load(
            ptfile_path, map_location=torch.device("cpu"), weights_only=False
        )
    except Exception as e:
        pytest.fail(f"load file {ptfile_path} failed: {str(e)}")

    input_data = _add_is_varlen(
        convert_tensor_with_device_type(
            data["npu_input"]["input_data"], device_type="npu"
        )
    )
    chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra[data["npu_input"]["grid"]](
        **input_data
    )

    for name in ["A", "Aqk"]:
        datafp32 = data["gpu_output"][name]["data1"]
        datafp64 = data["gpu_output"][name]["data2"]
        npu_output = input_data[name].cpu()

        print(f"\n--- {name} ---")
        print(f"计算NPU数据：")
        relative_max_npu, relative_mean_npu, rmse_npu = cal_precision(
            npu_output, datafp64
        )
        print(f"计算GPU数据：")
        relative_max_gpu, relative_mean_gpu, rmse_gpu = cal_precision(
            datafp32, datafp64
        )
        print(
            f"最大相对误差比: {relative_max_npu / relative_max_gpu}, 平均相对误差比: {relative_mean_npu / relative_mean_gpu}, 均方根误差比: {rmse_npu / rmse_gpu}"
        )

        if (relative_max_npu / relative_max_gpu) > 2:
            pytest.fail(f"{name} 三方精度比对，最大相对误差比大于2")
        elif (relative_mean_npu / relative_mean_gpu) > 1.2:
            pytest.fail(f"{name} 三方精度比对，平均相对误差比大于1.2")
        elif (rmse_npu / rmse_gpu) > 1.2:
            pytest.fail(f"{name} 三方精度比对，均方根误差比1.2")
        else:
            print(f"{name} pass")


if __name__ == "__main__":
    print("=" * 60)
    print("泛化精度测试")
    print("=" * 60)
    for i, cfg in enumerate(GENERALIZED_CONFIGS):
        print(f"\n--- Config {i + 1}/{len(GENERALIZED_CONFIGS)} ---")
        test_generalized(cfg)

    print("\n" + "=" * 60)
    print("pt文件精度测试 + 性能测试")
    print("=" * 60)
    ptfile_path = "chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra_v3.pt"
    test_context_fwd_kernel(ptfile_path)
    data = torch.load(ptfile_path, map_location=torch.device("cpu"), weights_only=False)
    input_data = _add_is_varlen(
        convert_tensor_with_device_type(
            data["npu_input"]["input_data"], device_type="npu"
        )
    )
    profiling_test(fn_triton, args=(data["npu_input"], input_data))

    from test_perf_utils import print_perf_result

    print_perf_result()
