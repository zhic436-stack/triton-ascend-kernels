import sys
import os
import time

import pytest
import torch
import numpy as np

# 添加项目根目录到 Python 路径
# 获取当前文件所在目录的父目录（项目根目录）
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.insert(0, project_root)

# 从kernel目录导入算子
from kernel.bicubic_kernel import upsample_bicubic2d_triton

# 尝试导入torch_npu（如果可用）
try:
    import torch_npu

    HAS_NPU = True
except ImportError:
    HAS_NPU = False


class TestUpsampleBicubic2d:
    """双三次插值上采样算子测试套件"""

    @pytest.fixture(autouse=True)
    def setup(self):
        """测试初始化"""
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # 华为 NPU 环境检测
        if HAS_NPU and torch_npu.npu.is_available():
            self.device = "npu"
            print("Using Huawei NPU device")
        print(f"Running tests on device: {self.device}")

    @pytest.mark.parametrize("align_corners", [False, True])
    @pytest.mark.parametrize("scale_factor", [0.5, 1.0, 1.5, 2.0, 3.0, 4.0])
    @pytest.mark.parametrize(
        "input_shape",
        [
            (1, 3, 32, 32),
            (1, 1, 64, 64),
            (4, 3, 16, 16),
            (2, 3, 7, 7),  # 奇数尺寸
            (1, 3, 8, 12),  # 非方形输入
        ],
    )
    def test_accuracy(self, input_shape, scale_factor, align_corners):
        """精度测试：与 PyTorch 原生实现对齐"""
        torch.manual_seed(42)

        # 创建 NCHW 输入
        x = torch.rand(*input_shape, device=self.device)

        # Triton 实现
        y_triton = upsample_bicubic2d_triton(
            x, scale_factor, align_corners=align_corners
        )

        # PyTorch 参考
        y_torch = torch.nn.functional.interpolate(
            x, scale_factor=scale_factor, mode="bicubic", align_corners=align_corners
        )

        # 精度验证
        max_error = torch.max(torch.abs(y_triton - y_torch))
        mse_error = torch.mean((y_triton - y_torch) ** 2)

        print(
            f"\nShape: {input_shape}, Scale: {scale_factor}, "
            f"align_corners: {align_corners}"
        )
        print(f"  Max error: {max_error:.6e}")
        print(f"  MSE error: {mse_error:.6e}")

        # 对于float16，放宽精度要求
        if x.dtype == torch.float16:
            assert max_error < 1e-3, f"Max error {max_error:.6e} exceeds 1e-3"
            assert mse_error < 1e-6, f"MSE error {mse_error:.6e} exceeds 1e-6"
        else:
            assert max_error < 1e-5, f"Max error {max_error:.6e} exceeds 1e-5"
            assert mse_error < 1e-9, f"MSE error {mse_error:.6e} exceeds 1e-9"

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
    def test_dtype_support(self, dtype):
        """数据类型支持测试"""
        if dtype == torch.float16 and self.device == "cpu":
            pytest.skip("float16 not supported on CPU")

        x = torch.rand(1, 3, 32, 32, device=self.device, dtype=dtype)

        try:
            y = upsample_bicubic2d_triton(x, scale_factor=2.0)
            assert y.dtype == dtype, f"Output dtype {y.dtype} != input dtype {dtype}"
            assert y.shape == (1, 3, 64, 64), f"Unexpected shape {y.shape}"
            print(f"✓ {dtype} test passed")
        except Exception as e:
            pytest.fail(f"Failed on {dtype}: {e}")

    def test_extreme_sizes(self):
        """极端尺寸测试"""
        test_cases = [
            (1, 3, 1, 1, 2.0),  # 极小尺寸
            (1, 3, 4, 4, 0.5),  # 下采样
            (1, 3, 100, 100, 2.0),  # 中等尺寸
            (1, 3, 256, 256, 0.25),  # 大尺寸下采样
        ]

        for N, C, H, W, scale in test_cases:
            x = torch.randn(N, C, H, W, device=self.device)
            y = upsample_bicubic2d_triton(x, scale_factor=scale)
            expected_H = int(H * scale)
            expected_W = int(W * scale)
            assert y.shape == (
                N,
                C,
                expected_H,
                expected_W,
            ), f"Expected {(N, C, expected_H, expected_W)}, got {y.shape}"
            print(f"✓ Extreme size test passed: {x.shape} -> {y.shape}")

    def test_batch_processing(self):
        """批处理测试"""
        x = torch.rand(8, 3, 32, 32, device=self.device)
        y = upsample_bicubic2d_triton(x, 2.0)

        assert y.shape == (8, 3, 64, 64)
        print(f"✓ Batch processing test passed: {x.shape} -> {y.shape}")


# 如果直接运行此文件
if __name__ == "__main__":
    # 运行快速测试

    # 也可以运行pytest
    # 取消注释下面的行来运行所有测试
    pytest.main([__file__, "-v", "-s", "--tb=short"])
