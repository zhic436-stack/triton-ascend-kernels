# -*- coding: utf-8 -*-
# MSELoss测试用例 - 使用 torch.allclose 检查误差

import sys
import logging
import torch
import torch.nn as nn

logging.basicConfig(level=logging.INFO)
sys.path.append("../kernel/")
from mse_loss import mse_loss, DEVICE


# 测试用例
test_cases = [
    ((2**7,), torch.float32, "1D 小张量"),
    ((2**7,), torch.float16, "1D 小张量"),
    ((2**10,), torch.float32, "1D 中等张量"),
    ((2**10,), torch.float16, "1D 中等张量"),
    ((2**20,), torch.float32, "1D 大张量"),
    ((2**20,), torch.float16, "1D 大张量"),
    ((10**6,), torch.float32, "1D 非2的整数幂"),
    ((10**6,), torch.float16, "1D 非2的整数幂"),
    ((2**4, 2**6, 2**6), torch.float32, "3D 小张量 [16, 64, 64]"),
    ((2**4, 2**6, 2**6), torch.float16, "3D 小张量 [16, 64, 64]"),
]


def test_mse_loss_with_shape(shape, dtype):
    logging.info(f"{'='*60}")
    logging.info(f"Testing with dtype: {dtype}, shape: {shape}")
    logging.info(f"{'='*60}")

    x = torch.rand(shape, device=DEVICE, dtype=dtype) * 2 - 1
    y = torch.rand(shape, device=DEVICE, dtype=dtype) * 2 - 1

    # 根据数据类型设置精度
    if dtype == torch.float16:
        rtol = 1e-3
        atol = 1e-3
    else:  # float32
        rtol = 1e-5
        atol = 1e-5

    reductions = ["none", "mean", "sum"]
    # reductions = ["mean"]

    passed = 0
    failed = 0

    for reduction in reductions:
        logging.info(f"--- Test reduction='{reduction}' ---")
        try:
            output_torch = nn.MSELoss(reduction=reduction)(x, y)
            output_triton = mse_loss(x, y, reduction=reduction)

            # 检查是否有 inf 或 nan
            has_inf_torch = torch.isinf(output_torch).any()
            has_inf_triton = torch.isinf(output_triton).any()
            has_nan_torch = torch.isnan(output_torch).any()
            has_nan_triton = torch.isnan(output_triton).any()

            is_abnormal = (
                has_inf_torch or has_inf_triton or has_nan_torch or has_nan_triton
            )
            if is_abnormal:
                # 如果有 inf 或 nan，检查它们是否一致
                if has_inf_torch and has_inf_triton:
                    logging.info(f"  WARNING: Both outputs are inf (overflow)")
                    logging.info("✓ Test PASSED (both are inf)")
                    passed += 1
                elif has_nan_torch and has_nan_triton:
                    logging.info(f"  WARNING: Both outputs are NaN")
                    logging.info("✓ Test PASSED (both are NaN)")
                    passed += 1
                else:
                    logging.info(
                        f"  WARNING: output_torch contains inf={has_inf_torch}, nan={has_nan_torch}"
                    )
                    logging.info(
                        f"  WARNING: output_triton contains inf={has_inf_triton}, nan={has_nan_triton}"
                    )
                    logging.info(f"  output_torch: {output_torch}")
                    logging.info(f"  output_triton: {output_triton}")
                    logging.info("✗ Test FAILED - one is inf/nan but other is not")
                    failed += 1
            else:
                # 使用 torch.allclose 检查误差
                # 对于 sum 操作，由于 atomic_add 累加误差，需要更大的 atol
                current_atol = atol
                if reduction == "sum":
                    current_atol = 1.0  # 允许累加误差

                is_close = torch.allclose(
                    output_torch, output_triton, rtol=rtol, atol=current_atol
                )
                max_diff = torch.max(torch.abs(output_torch - output_triton)).item()

                logging.info(f"Maximum difference: {max_diff}")
                logging.info(f"rtol={rtol}, atol={current_atol}")

                if is_close:
                    logging.info("✓ Test PASSED")
                    passed += 1
                else:
                    logging.info(f"output_torch: {output_torch}")
                    logging.info(f"output_triton: {output_triton}")
                    logging.info("✗ Test FAILED - torch.allclose returned False")
                    failed += 1

        except Exception as e:
            logging.info(f"✗ Test FAILED with error: {e}")
            import traceback

            traceback.print_exc()
            failed += 1

    return passed, failed


def main():
    logging.info("MSELoss Test Suite - 使用 torch.allclose 检查误差")
    logging.info(f"Device: {DEVICE}")

    total_passed = 0
    total_failed = 0

    for shape, dtype, desc in test_cases:
        logging.info(f"\nTest case: {desc}")
        passed, failed = test_mse_loss_with_shape(shape, dtype)
        total_passed += passed
        total_failed += failed

    # 打印统计结果
    total_tests = total_passed + total_failed
    logging.info(f"\n{'='*60}")
    logging.info(f"测试统计结果:")
    logging.info(f"  总测试项: {total_tests}")
    logging.info(f"  ✓ 成功: {total_passed}")
    logging.info(f"  ✗ 失败: {total_failed}")
    if total_failed == 0:
        logging.info(f"  所有测试通过！")
    else:
        logging.info(f"  通过率: {total_passed/total_tests*100:.1f}%")
    logging.info(f"{'='*60}")


if __name__ == "__main__":
    main()
