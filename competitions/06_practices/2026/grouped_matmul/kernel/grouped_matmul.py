import torch
import triton
import triton.language as tl


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    elif hasattr(torch, "npu") and torch.npu.is_available():
        return "npu"
    else:
        return "cpu"


DEVICE = get_device()

# DTYPE 枚举常量，供核函数内 tl.constexpr 比较使用
D_FP32: tl.constexpr = tl.constexpr(0)
D_FP16: tl.constexpr = tl.constexpr(1)
D_FP8E4: tl.constexpr = tl.constexpr(2)
D_FP8E5: tl.constexpr = tl.constexpr(3)


def _get_dtype_id(dt):
    if dt == torch.float32:
        return 0
    if dt == torch.float16:
        return 1
    if dt == torch.float8_e4m3fn:
        return 2
    if dt == torch.float8_e5m2:
        return 3
    raise ValueError(f"unsupported dtype: {dt}")


@triton.jit
def grouped_matmul_kernel(
    a_ptrs_arr,
    b_ptrs_arr,
    c_ptrs_arr,
    gemm_sizes_arr,
    lds_arr,
    tile_offsets_arr,
    tile_to_gemm_idx_arr,
    DTYPE: tl.constexpr,
    DTYPE_OUT: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr = 32,
    BLOCK_SIZE_N: tl.constexpr = 32,
    BLOCK_SIZE_K: tl.constexpr = 64,
):
    # 编译期确定 A/B 指针类型
    if DTYPE == D_FP32:
        a_b_ptr_ty = tl.pointer_type(tl.float32)
    elif DTYPE == D_FP16:
        a_b_ptr_ty = tl.pointer_type(tl.float16)
    elif DTYPE == D_FP8E4:
        a_b_ptr_ty = tl.pointer_type(tl.float8e4nv)
    else:
        a_b_ptr_ty = tl.pointer_type(tl.float8e5)

    if DTYPE_OUT == D_FP32:
        c_ptr_ty = tl.pointer_type(tl.float32)
    else:
        c_ptr_ty = tl.pointer_type(tl.float16)

    pid = tl.program_id(0)
    g = tl.load(tile_to_gemm_idx_arr + pid)

    gm = tl.load(gemm_sizes_arr + g * 3 + 0)
    gn = tl.load(gemm_sizes_arr + g * 3 + 1)
    gk = tl.load(gemm_sizes_arr + g * 3 + 2)
    lda = tl.load(lds_arr + g * 3 + 0)
    ldb = tl.load(lds_arr + g * 3 + 1)
    ldc = tl.load(lds_arr + g * 3 + 2)
    tile_start = tl.load(tile_offsets_arr + g)

    a_ptr = tl.load(a_ptrs_arr + g).to(a_b_ptr_ty)
    b_ptr = tl.load(b_ptrs_arr + g).to(a_b_ptr_ty)
    c_ptr = tl.load(c_ptrs_arr + g).to(c_ptr_ty)

    tile_idx_in_g = pid - tile_start
    num_n_tiles = tl.cdiv(gn, BLOCK_SIZE_N)
    mi = tile_idx_in_g // num_n_tiles
    ni = tile_idx_in_g % num_n_tiles

    offs_m = mi * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = ni * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for kk in range(tl.cdiv(gk, BLOCK_SIZE_K)):
        k_base = kk * BLOCK_SIZE_K
        a_ptrs = a_ptr + offs_m[:, None] * lda + (k_base + offs_k)[None, :]
        b_ptrs = b_ptr + (k_base + offs_k)[:, None] * ldb + offs_n[None, :]

        valid_k = (k_base + offs_k) < gk
        mask_a = (offs_m[:, None] < gm) & valid_k[None, :]
        mask_b = valid_k[:, None] & (offs_n[None, :] < gn)

        a = tl.load(a_ptrs, mask=mask_a, other=0.0)
        b = tl.load(b_ptrs, mask=mask_b, other=0.0)
        acc += tl.dot(a, b)

    if DTYPE_OUT == D_FP32:
        c = acc
    else:
        c = acc.to(tl.float16)

    offs_cm = mi * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = ni * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + offs_cm[:, None] * ldc + offs_cn[None, :]
    mask_c = (offs_cm[:, None] < gm) & (offs_cn[None, :] < gn)
    tl.store(c_ptrs, c, mask=mask_c)


def group_gemm_fn(group_A, group_B):
    assert len(group_A) == len(group_B)
    group_size = len(group_A)

    input_dtype = group_A[0].dtype
    dtype_id = _get_dtype_id(input_dtype)
    for A in group_A:
        assert A.dtype == input_dtype
    for B in group_B:
        assert B.dtype == input_dtype

    is_fp8 = input_dtype in (torch.float8_e4m3fn, torch.float8_e5m2)

    # fp8 输入时输出为 fp16（fp8 精度不足以存储累加结果），否则输出与输入同类型
    output_dtype = torch.float16 if is_fp8 else input_dtype
    output_dtype_id = _get_dtype_id(output_dtype)

    a_addrs, b_addrs, c_addrs = [], [], []
    gemm_sizes, lds, group_C = [], [], []

    for i in range(group_size):
        A, B = group_A[i], group_B[i]
        M, K = A.shape
        K, N = B.shape
        C = torch.empty((M, N), device=DEVICE, dtype=output_dtype)

        group_C.append(C)
        a_addrs.append(A.data_ptr())
        b_addrs.append(B.data_ptr())
        c_addrs.append(C.data_ptr())
        gemm_sizes += [M, N, K]
        lds += [A.stride(0), B.stride(0), C.stride(0)]

    BLOCK_SIZE_M, BLOCK_SIZE_N = 32, 32
    BLOCK_SIZE_K = 128 if is_fp8 else 64

    tile_offsets, tile_to_gemm_idx = [0], []

    for i in range(group_size):
        M, K = group_A[i].shape
        K, N = group_B[i].shape
        num_m_tiles = triton.cdiv(M, BLOCK_SIZE_M)
        num_n_tiles = triton.cdiv(N, BLOCK_SIZE_N)
        num_tiles = num_m_tiles * num_n_tiles

        tile_to_gemm_idx.extend([i] * num_tiles)
        tile_offsets.append(tile_offsets[-1] + num_tiles)

    total_tiles = tile_offsets[-1]

    d_a_ptrs = torch.tensor(a_addrs, device=DEVICE)
    d_b_ptrs = torch.tensor(b_addrs, device=DEVICE)
    d_c_ptrs = torch.tensor(c_addrs, device=DEVICE)
    d_gemm_sizes = torch.tensor(gemm_sizes, dtype=torch.int32, device=DEVICE)
    d_lds = torch.tensor(lds, dtype=torch.int32, device=DEVICE)
    d_tile_offsets = torch.tensor(tile_offsets[:-1], dtype=torch.int64, device=DEVICE)
    d_tile_to_gemm_idx = torch.tensor(
        tile_to_gemm_idx, dtype=torch.int32, device=DEVICE
    )

    grid = (total_tiles,)
    grouped_matmul_kernel[grid](
        d_a_ptrs,
        d_b_ptrs,
        d_c_ptrs,
        d_gemm_sizes,
        d_lds,
        d_tile_offsets,
        d_tile_to_gemm_idx,
        DTYPE=dtype_id,
        DTYPE_OUT=output_dtype_id,
        BLOCK_SIZE_M=BLOCK_SIZE_M,
        BLOCK_SIZE_N=BLOCK_SIZE_N,
        BLOCK_SIZE_K=BLOCK_SIZE_K,
    )

    return group_C


# ============== 测试代码 ==============
def test_dtype(dtype, name, atol=1e-3):
    print(f"\n{'=' * 60}")
    print(f"Testing dtype: {name}")
    print(f"{'=' * 60}")

    torch.manual_seed(42)

    a1 = torch.tensor(
        [[1, 2, 3, 4], [4, 3, 2, 1], [5, 6, 7, 8], [8, 7, 6, 5]],
        device=DEVICE,
        dtype=torch.float32,
    ).to(dtype)
    b1 = torch.tensor(
        [[1, 1, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3], [4, 4, 4, 4]],
        device=DEVICE,
        dtype=torch.float32,
    ).to(dtype)
    a2 = torch.tensor(
        [[3, 4, 5], [2, 3, 4], [2, 3, 4], [5, 6, 7]], device=DEVICE, dtype=torch.float32
    ).to(dtype)
    b2 = torch.tensor([[1, 1], [2, 2], [3, 3]], device=DEVICE, dtype=torch.float32).to(
        dtype
    )
    a3 = (torch.rand((128, 256), device=DEVICE, dtype=torch.float32) * 10).to(dtype)
    b3 = (torch.rand((256, 64), device=DEVICE, dtype=torch.float32) * 5).to(dtype)

    group_A = [a1, a2, a3]
    group_B = [b1, b2, b3]

    tri_out = group_gemm_fn(group_A, group_B)

    # fp8 输入时，核函数输出为 fp16，ref 也用 fp32 计算后转 fp16 比较
    is_fp8 = dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
    if is_fp8:
        ref_out = [
            torch.matmul(a.to(torch.float16), b.to(torch.float16))
            for a, b in zip(group_A, group_B)
        ]
    else:
        ref_out = [torch.matmul(a, b) for a, b in zip(group_A, group_B)]

    all_ok = True
    for i in range(len(group_A)):
        if torch.allclose(tri_out[i], ref_out[i], atol=atol):
            print(f"  GEMM {i} passed!")
        else:
            print(f"  GEMM {i} failed!")
            abs_err = torch.abs(tri_out[i] - ref_out[i])
            max_err = torch.max(abs_err).item()
            print(f"  最大误差: {max_err:.6f}")
            all_ok = False

    return all_ok


if __name__ == "__main__":
    final_result = True

    if not test_dtype(torch.float32, "FP32", atol=1e-3):
        final_result = False

    if not test_dtype(torch.float16, "FP16", atol=0.5):
        final_result = False

    if not test_dtype(torch.float8_e4m3fn, "FP8_E4M3", atol=0.5):
        final_result = False

    if not test_dtype(torch.float8_e5m2, "FP8_E5M2", atol=1.0):
        final_result = False

    print(f"\n{'=' * 60}")
    if final_result:
        print("  全部测试通过!")
    else:
        print("  部分测试失败.")
    print(f"{'=' * 60}")
