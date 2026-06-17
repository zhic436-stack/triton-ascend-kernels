import os
import sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kernel"))
from grouped_matmul import group_gemm_fn, get_device

DEVICE = get_device()


# ============== 工业级全面测试用例 ==============
def run_test_case(group_A, group_B, test_name, dtype, atol=1e-3):
    """
    运行单个测试用例并验证结果
    """
    dtype_str = str(dtype).split(".")[-1]  # 把 'torch.float32' 变成 'float32'

    print(f"\n[Test] {test_name} (dtype: {dtype_str})")
    print("-" * 60)

    try:
        # 计算
        tri_out = group_gemm_fn(group_A, group_B)
        # FP8 输入时 PyTorch 不支持直接 matmul，转为 FP16 计算参考结果
        is_fp8 = dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
        if is_fp8:
            ref_out = [
                torch.matmul(a.to(torch.float16), b.to(torch.float16))
                for a, b in zip(group_A, group_B)
            ]
        else:
            ref_out = [torch.matmul(a, b) for a, b in zip(group_A, group_B)]
    except Exception as e:
        print(f"❌ FAILED: 运行时报错 - {e}")
        import traceback

        traceback.print_exc()
        return False

    # 验证
    all_ok = True
    for i, _ in enumerate(group_A):
        # 为了数值稳定，都转 FP32 比较
        tri_f32 = tri_out[i].to(torch.float32)
        ref_f32 = ref_out[i].to(torch.float32)

        if torch.allclose(tri_f32, ref_f32, atol=atol):
            print(
                f"  ✅ GEMM {i}: Shape {group_A[i].shape} x {group_B[i].shape} - PASSED"
            )
        else:
            print(
                f"  ❌ GEMM {i}: Shape {group_A[i].shape} x {group_B[i].shape} - FAILED"
            )
            # 计算并打印误差详情
            abs_err = torch.abs(tri_f32 - ref_f32)
            max_err_val = torch.max(abs_err).item()
            mean_err_val = torch.mean(abs_err).item()

            # 找到最大误差的位置
            idx_flat = abs_err.argmax()
            coord = torch.unravel_index(idx_flat, abs_err.shape)
            row, col = coord[0].item(), coord[1].item()

            print(f"     最大绝对误差: {max_err_val:.6f} @ ({row}, {col})")
            print(f"     平均绝对误差: {mean_err_val:.6f}")
            print(
                f"     Triton值: {tri_out[i][row, col].item():.6f}, Ref值: {ref_out[i][row, col].item():.6f}"
            )
            all_ok = False

    return all_ok


def generate_test_matrix(shape, dtype, value_type="random"):
    """
    生成不同类型的测试矩阵
    value_type: "random", "small", "large", "ones", "zeros", "identity", "sparse"
    """
    # FP8 不支持直接用 rand/randint 创建，先用 FP16 生成再转换
    is_fp8 = dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
    gen_dtype = torch.float16 if is_fp8 else dtype

    if value_type == "zeros":
        result = torch.zeros(shape, device=DEVICE, dtype=gen_dtype)
    elif value_type == "ones":
        result = torch.ones(shape, device=DEVICE, dtype=gen_dtype)
    elif value_type == "identity":
        m, n = shape
        min_dim = min(m, n)
        result = torch.zeros(shape, device=DEVICE, dtype=gen_dtype)
        result[:min_dim, :min_dim] = torch.eye(min_dim, device=DEVICE, dtype=gen_dtype)
    elif value_type == "small":
        result = torch.randint(-2, 3, shape, device=DEVICE).to(gen_dtype)
    elif value_type == "large":
        if is_fp8 and dtype == torch.float8_e4m3fn:
            scale = 5.0  # e4m3fn 范围小，保守取值防止大 K 时 FP16 累加溢出
        elif is_fp8 and dtype == torch.float8_e5m2:
            scale = 50.0  # e5m2 范围较大，但仍然控制防止溢出
        elif gen_dtype == torch.float16:
            scale = 100.0
        else:
            scale = 1000.0
        result = (torch.rand(shape, device=DEVICE, dtype=gen_dtype) - 0.5) * 2 * scale
    elif value_type == "sparse":
        result = torch.rand(shape, device=DEVICE, dtype=gen_dtype)
        if is_fp8:
            # rand() 输出范围 (0,1)，对 FP8 来说太小，随机乘 scale 扩宽数值范围
            result = result * (torch.rand(1, device=DEVICE).item() * 8 + 1)
        mask = torch.rand(shape, device=DEVICE) > 0.9
        result[~mask] = 0.0
    else:  # "random"
        result = torch.rand(shape, device=DEVICE, dtype=gen_dtype)
        if is_fp8:
            result = result * (torch.rand(1, device=DEVICE).item() * 8 + 1)

    if is_fp8:
        result = result.to(dtype)
    return result


def full_suite_test():
    print("\n" + "=" * 60)
    print("开始运行全面测试套件")
    print("=" * 60)

    torch.manual_seed(42)
    final_result = True

    # 测试两种 dtype
    for dtype in [torch.float32, torch.float16, torch.float8_e4m3fn, torch.float8_e5m2]:
        print(f"\n\n{'=' * 60}")
        print(f"当前测试数据类型: {dtype}")
        print(f"{'=' * 60}")

        # 设置该 dtype 的误差容忍度
        if dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            atol = 1.0
        elif dtype == torch.float16:
            atol = 0.5
        else:
            atol = 1e-3

        # ---------------------------------------------------------------------
        # 测试 1: 基础功能 - 小矩阵
        # ---------------------------------------------------------------------
        print("\n[Category 1] 基础功能测试")
        a1 = generate_test_matrix((4, 4), dtype, "random")
        b1 = generate_test_matrix((4, 4), dtype, "random")
        a2 = generate_test_matrix((8, 16), dtype, "random")
        b2 = generate_test_matrix((16, 32), dtype, "random")
        if not run_test_case([a1, a2], [b1, b2], "基础小矩阵", dtype, atol):
            final_result = False

        # ---------------------------------------------------------------------
        # 测试 2: 不同 Group Size
        # ---------------------------------------------------------------------
        print("\n[Category 2] Group Size 测试")
        for gs in [1, 3, 5, 10]:
            group_A = []
            group_B = []
            for _ in range(gs):
                group_A.append(generate_test_matrix((32, 64), dtype, "random"))
                group_B.append(generate_test_matrix((64, 32), dtype, "random"))
            if not run_test_case(group_A, group_B, f"Group Size = {gs}", dtype, atol):
                final_result = False

        # ---------------------------------------------------------------------
        # 测试 3: 奇数 Shape
        # ---------------------------------------------------------------------
        print("\n[Category 3] 奇数 Shape 测试")
        a1 = generate_test_matrix((145, 233), dtype, "random")  # 全是奇数
        b1 = generate_test_matrix((233, 511), dtype, "random")
        a2 = generate_test_matrix((3, 7), dtype, "random")
        b2 = generate_test_matrix((7, 5), dtype, "random")
        if not run_test_case([a1, a2], [b1, b2], "奇数维度", dtype, atol):
            final_result = False

        # ---------------------------------------------------------------------
        # 测试 4: 极端 Shape (向量/外积)
        # ---------------------------------------------------------------------
        print("\n[Category 4] 极端 Shape 测试 (1xN / Nx1)")
        # 向量内积 -> 标量 (1x1)
        a_vec = generate_test_matrix((1, 1024), dtype, "random")
        b_vec = generate_test_matrix((1024, 1), dtype, "random")
        # 向量外积 -> 矩阵
        a_col = generate_test_matrix((512, 1), dtype, "random")
        b_row = generate_test_matrix((1, 512), dtype, "random")
        # 瘦高矩阵 x 矮胖矩阵
        a_tall = generate_test_matrix((1024, 32), dtype, "random")
        b_wide = generate_test_matrix((32, 1024), dtype, "random")

        if not run_test_case(
            [a_vec, a_col, a_tall],
            [b_vec, b_row, b_wide],
            "极端Shape (向量/外积)",
            dtype,
            atol,
        ):
            final_result = False

        # ---------------------------------------------------------------------
        # 测试 5: 特殊矩阵
        # ---------------------------------------------------------------------
        print("\n[Category 5] 特殊矩阵测试")
        # 单位矩阵
        a_eye = generate_test_matrix((64, 64), dtype, "identity")
        b_eye = generate_test_matrix((64, 64), dtype, "identity")
        # 全 1 矩阵
        a_ones = generate_test_matrix((32, 32), dtype, "ones")
        b_ones = generate_test_matrix((32, 32), dtype, "ones")
        # 全 0 矩阵
        a_zeros = generate_test_matrix((16, 24), dtype, "zeros")
        b_rand = generate_test_matrix((24, 16), dtype, "random")
        # 稀疏矩阵
        a_sparse = generate_test_matrix((64, 64), dtype, "sparse")
        b_sparse = generate_test_matrix((64, 64), dtype, "sparse")

        if not run_test_case(
            [a_eye, a_ones, a_zeros, a_sparse],
            [b_eye, b_ones, b_rand, b_sparse],
            "特殊矩阵 (单位/全1/全0/稀疏)",
            dtype,
            atol,
        ):
            final_result = False

        # ---------------------------------------------------------------------
        # 测试 6: 不同数值范围
        # ---------------------------------------------------------------------
        print("\n[Category 6] 数值范围测试")
        # 小数值
        a_small = generate_test_matrix((64, 64), dtype, "small")
        b_small = generate_test_matrix((64, 64), dtype, "small")
        # 大数值
        a_large = generate_test_matrix((64, 64), dtype, "large")
        b_large = generate_test_matrix((64, 64), dtype, "large")

        if not run_test_case(
            [a_small, a_large], [b_small, b_large], "数值范围 (小/大)", dtype, atol
        ):
            final_result = False

        # ---------------------------------------------------------------------
        # 测试 7: 极小 K 维度 (K=1)
        # ---------------------------------------------------------------------
        print("\n[Category 7] 极小 K 维度测试 (K=1)")
        a_k1 = generate_test_matrix((128, 1), dtype, "random")
        b_k1 = generate_test_matrix((1, 128), dtype, "random")
        if not run_test_case([a_k1], [b_k1], "K=1 (外积)", dtype, atol):
            final_result = False

        # ---------------------------------------------------------------------
        # 测试 8: 混合 Shape 大杂烩
        # ---------------------------------------------------------------------
        print("\n[Category 8] 混合 Shape 压力测试")
        group_A_mix = [
            generate_test_matrix((1, 100), dtype, "random"),
            generate_test_matrix((257, 129), dtype, "random"),  # 奇数
            generate_test_matrix((64, 64), dtype, "identity"),
            generate_test_matrix((1024, 512), dtype, "large"),
        ]
        group_B_mix = [
            generate_test_matrix((100, 1), dtype, "random"),
            generate_test_matrix((129, 33), dtype, "random"),
            generate_test_matrix((64, 128), dtype, "ones"),
            generate_test_matrix((512, 64), dtype, "random"),
        ]
        if not run_test_case(group_A_mix, group_B_mix, "混合Shape大杂烩", dtype, atol):
            final_result = False

    # -------------------------------------------------------------------------
    # 最终总结
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("全面测试套件执行完毕")
    print("=" * 60)
    if final_result:
        print("🎉 恭喜！所有测试用例全部通过！")
    else:
        print("⚠️  部分测试用例失败，请检查上述日志。")
    print("=" * 60)


if __name__ == "__main__":
    # 运行全面测试
    full_suite_test()
