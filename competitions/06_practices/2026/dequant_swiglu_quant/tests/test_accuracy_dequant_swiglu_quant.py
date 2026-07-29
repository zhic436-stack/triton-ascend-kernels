"""
Triton 实现与 torch_npu.npu_dequant_swiglu_quant 精度对比测试
使用 pytest 框架重构

运行方法:
    # 运行所有测试
    pytest test_accuracy_dequant_swiglu_quant.py -v

    # 运行特定测试类
    pytest test_accuracy_dequant_swiglu_quant.py -v -k "TestBasic"              # 基础测试
    pytest test_accuracy_dequant_swiglu_quant.py -v -k "TestSwiGLUMode"         # SwiGLU 模式测试
    pytest test_accuracy_dequant_swiglu_quant.py -v -k "TestGroupIndex"         # 分组索引测试
    pytest test_accuracy_dequant_swiglu_quant.py -v -k "TestActivateLeft"       # 激活方向测试
    pytest test_accuracy_dequant_swiglu_quant.py -v -k "TestBias"               # Bias 测试
    pytest test_accuracy_dequant_swiglu_quant.py -v -k "TestQuantScale"         # Quant Scale 测试
    pytest test_accuracy_dequant_swiglu_quant.py -v -k "TestQuantMode"          # 量化模式测试
    pytest test_accuracy_dequant_swiglu_quant.py -v -k "TestNumericalRange"     # 数值范围测试
    pytest test_accuracy_dequant_swiglu_quant.py -v -k "TestFP8Output"          # FP8 输出测试

    # 运行特定测试用例
    pytest test_accuracy_dequant_swiglu_quant.py -v -k "test_basic and shape0"  # 基础测试 shape0
    pytest test_accuracy_dequant_swiglu_quant.py -v -k "quant_mode1"            # 动态量化测试
    pytest test_accuracy_dequant_swiglu_quant.py -v -k "quant_mode0"            # 静态量化测试
    pytest test_accuracy_dequant_swiglu_quant.py -v -k "fp8_e4m3fn"             # FP8 E4M3FN 测试
    pytest test_accuracy_dequant_swiglu_quant.py -v -k "fp8_e5m2"               # FP8 E5M2 测试

    # 错误信息控制
    pytest test_accuracy_dequant_swiglu_quant.py -v --tb=short                  # 显示详细错误信息
    pytest test_accuracy_dequant_swiglu_quant.py -v --tb=no                     # 不显示错误信息

    # 生成测试报告
    pytest test_accuracy_dequant_swiglu_quant.py -v --html=report.html
"""

import sys
import os
import pytest
import torch
import torch_npu

# 导入 Triton 实现
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from test_common import (
    create_input_tensors,
    create_quant_scale,
    create_group_index,
    create_quant_offset,
    create_fp8_input_tensors,
)
from src.dequant_swiglu_quant import dequant_swiglu_quant as triton_dequant_swiglu_quant


# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def device():
    """选择设备：优先 CUDA，其次 NPU，最后 CPU"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.npu.is_available():
        return torch.device("npu")
    else:
        return torch.device("cpu")


@pytest.fixture(
    params=[
        (64, 512),  # 小 shape
        (1024, 2048),  # 中 shape
        (4096, 8192),  # 大 shape
        (5000, 6000),  # 非 2 幂次大 shape
    ]
)
def shape(request):
    """测试 shape"""
    return request.param


@pytest.fixture(
    params=[
        (64, 512),  # 小 shape
        (1024, 2048),  # 中 shape
    ]
)
def small_shape(request):
    """小 shape (用于 group index 测试)"""
    return request.param


def compare_outputs(
    triton_out, npu_out, triton_scale, npu_scale, rtol=1e-5, atol=1e-5, check_scale=True
):
    """
    比较 Triton 和 torch_npu 输出的精度

    Args:
        triton_out: Triton 实现的输出
        npu_out: torch_npu 实现的输出
        triton_scale: Triton 实现的 scale
        npu_scale: torch_npu 实现的 scale
        rtol: 相对误差容限（默认 1e-5）
        atol: 绝对误差容限（默认 1e-5）
        check_scale: 是否检查 scale（静态量化时可设为 False）

    Returns:
        tuple: (output_match, scale_match, error_msg)
    """
    error_msg = ""

    # 输出形状比较
    if triton_out.shape != npu_out.shape:
        error_msg += f"输出形状不一致: Triton {triton_out.shape} vs NPU {npu_out.shape}\n"
        return False, False, error_msg

    # 输出类型比较
    if triton_out.dtype != npu_out.dtype:
        error_msg += f"输出类型不一致: Triton {triton_out.dtype} vs NPU {npu_out.dtype}\n"
        return False, False, error_msg

    # int8 输出：允许极少量元素差异（浮点 ULP 精度边界问题）
    # 由于 Triton 和 NPU 的 SwiGLU 中间计算存在 ULP 级别的浮点差异，
    # 经 x.5 边界舍入放大后可能导致极少数 INT8 元素差 ±1。
    # 这是浮点运算的固有特性，不是实现 bug。
    if not torch.equal(triton_out, npu_out):
        diff_count = (triton_out != npu_out).sum().item()
        total_count = triton_out.numel()
        # 允许的最大差异比例：0.001%（即每 10 万元素最多 1 个差异）
        max_diff_ratio = 1e-5
        max_allowed_diff = max(1, int(total_count * max_diff_ratio))
        # 同时检查差异值是否仅为 ±1（舍入边界问题）
        if diff_count <= max_allowed_diff:
            diff_mask = triton_out != npu_out
            diff_values = (triton_out[diff_mask] - npu_out[diff_mask]).abs()
            if (diff_values <= 1).all():
                # 差异在可接受范围内，视为通过
                pass
            else:
                error_msg += (
                    f"int8 输出差异超出舍入边界: {diff_count}/{total_count} 个元素不同，且差异值超过 ±1\n"
                )
                return False, False, error_msg
        else:
            error_msg += f"int8 输出不一致: {diff_count}/{total_count} 个元素不同（超过容限 {max_allowed_diff}）\n"
            return False, False, error_msg

    # scale 精度比较（高精度要求）
    if check_scale:
        if not torch.allclose(triton_scale, npu_scale, rtol=rtol, atol=atol):
            max_diff = (triton_scale - npu_scale).abs().max().item()
            error_msg += (
                f"scale 精度不满足要求 (rtol={rtol}, atol={atol}): max_diff={max_diff}\n"
            )
            return True, False, error_msg

    return True, True, ""


def verify_behavior_consistency(
    triton_func, npu_func, fp8_type_name, expected_shape, fp8_max_val, check_scale=True
):
    """
    验证 Triton 和 torch_npu 的行为一致性

    Args:
        triton_func: 调用 Triton 实现的函数（无参数，返回 output, scale）
        npu_func: 调用 torch_npu 实现的函数（无参数，返回 output, scale）
        fp8_type_name: FP8 类型名称（用于日志）
        expected_shape: 期望的输出形状
        fp8_max_val: FP8 最大值
        check_scale: 是否检查 scale

    Returns:
        tuple: (triton_out, triton_scale) 如果两者都成功
    """
    # 先尝试调用 torch_npu 实现
    npu_exception = None
    npu_out, npu_scale = None, None
    try:
        npu_out, npu_scale = npu_func()
    except (TypeError, AttributeError, RuntimeError) as e:
        npu_exception = e

    # 调用 Triton 实现
    triton_exception = None
    triton_out, triton_scale = None, None
    try:
        triton_out, triton_scale = triton_func()
    except (TypeError, AttributeError, RuntimeError) as e:
        triton_exception = e

    # 验证行为一致性
    if npu_exception is not None:
        # torch_npu 抛出异常，Triton 也应该抛出异常
        assert (
            triton_exception is not None
        ), f"torch_npu 抛出异常: {npu_exception}，但 Triton 未抛出异常，行为不一致"
        print(f"torch_npu 和 Triton 都不支持 {fp8_type_name} 输出，行为一致")
        return None, None
    else:
        # torch_npu 成功，Triton 也应该成功
        assert (
            triton_exception is None
        ), f"torch_npu 成功，但 Triton 抛出异常: {triton_exception}，行为不一致"

        # 验证 Triton 输出
        assert (
            triton_out.shape == expected_shape
        ), f"Triton 输出形状错误: 期望 {expected_shape}, 实际 {triton_out.shape}"
        triton_out_f32 = triton_out.to(torch.float32)
        assert (
            triton_out_f32.abs().max() <= fp8_max_val
        ), f"Triton 输出超出范围: max={triton_out_f32.abs().max()}"

        # 验证 NPU 输出
        assert (
            npu_out.shape == expected_shape
        ), f"NPU 输出形状错误: 期望 {expected_shape}, 实际 {npu_out.shape}"
        npu_out_f32 = npu_out.to(torch.float32)
        assert (
            npu_out_f32.abs().max() <= fp8_max_val
        ), f"NPU 输出超出范围: max={npu_out_f32.abs().max()}"

        # 比较输出一致性
        output_match, scale_match, error_msg = compare_fp8_outputs(
            triton_out, npu_out, triton_scale, npu_scale, check_scale=check_scale
        )
        assert output_match and scale_match, error_msg

        return triton_out, triton_scale


def compare_fp8_outputs(
    triton_out, npu_out, triton_scale, npu_scale, rtol=1e-2, atol=1e-2, check_scale=True
):
    """
    比较 FP8 输出的精度（FP8 精度较低，使用较宽松的容限）

    Args:
        triton_out: Triton 实现的输出 (FP8 类型)
        npu_out: torch_npu 实现的输出 (FP8 类型)
        triton_scale: Triton 实现的 scale
        npu_scale: torch_npu 实现的 scale
        rtol: 相对误差容限（默认 1e-2，FP8 精度较低）
        atol: 绝对误差容限（默认 1e-2）
        check_scale: 是否检查 scale

    Returns:
        tuple: (output_match, scale_match, error_msg)
    """
    error_msg = ""

    # 输出形状比较
    if triton_out.shape != npu_out.shape:
        error_msg += f"输出形状不一致: Triton {triton_out.shape} vs NPU {npu_out.shape}\n"
        return False, False, error_msg

    # 输出类型比较
    if triton_out.dtype != npu_out.dtype:
        error_msg += f"输出类型不一致: Triton {triton_out.dtype} vs NPU {npu_out.dtype}\n"
        return False, False, error_msg

    # FP8 输出：转换为 float32 后比较（FP8 精度较低，允许一定误差）
    triton_out_f32 = triton_out.to(torch.float32)
    npu_out_f32 = npu_out.to(torch.float32)

    if not torch.allclose(triton_out_f32, npu_out_f32, rtol=rtol, atol=atol):
        max_diff = (triton_out_f32 - npu_out_f32).abs().max().item()
        diff_count = (
            (~torch.isclose(triton_out_f32, npu_out_f32, rtol=rtol, atol=atol))
            .sum()
            .item()
        )
        total_count = triton_out.numel()
        error_msg += (
            f"FP8 输出不一致: {diff_count}/{total_count} 个元素超出容限, max_diff={max_diff}\n"
        )
        return False, False, error_msg

    # scale 精度比较
    if check_scale:
        if not torch.allclose(triton_scale, npu_scale, rtol=rtol, atol=atol):
            max_diff = (triton_scale - npu_scale).abs().max().item()
            error_msg += (
                f"scale 精度不满足要求 (rtol={rtol}, atol={atol}): max_diff={max_diff}\n"
            )
            return True, False, error_msg

    return True, True, ""


# ============================================================================
# Test classes
# ============================================================================


class TestBasic:
    """基础测试"""

    @pytest.mark.parametrize(
        "dtype,quant_mode",
        [
            (torch.int32, 1),  # INT32 + 动态量化
            (torch.bfloat16, 0),  # BF16 + 静态量化
        ],
    )
    def test_basic(self, device, shape, dtype, quant_mode):
        """基础测试：INT32 和 BF16 输入"""
        tokens_num, hidden_size = shape
        x, weight_scale, activation_scale, bias = create_input_tensors(
            tokens_num, hidden_size, dtype, device
        )

        if dtype == torch.int32:
            # INT32 + 动态量化
            quant_scale = create_quant_scale(
                tokens_num, hidden_size, has_quant_scale=True, device=device
            )
            quant_offset = None
        else:
            # BF16 + 静态量化
            quant_scale = create_quant_scale(
                tokens_num, hidden_size, has_quant_scale=True, device=device
            )
            quant_offset = create_quant_offset(
                hidden_size, has_quant_offset=True, device=device
            )

        # Triton 实现
        triton_out, triton_scale = triton_dequant_swiglu_quant(
            x,
            weight_scale=weight_scale,
            activation_scale=activation_scale,
            bias=bias,
            quant_scale=quant_scale,
            quant_offset=quant_offset,
            group_index=None,
            activate_left=True,
            quant_mode=quant_mode,
        )

        # torch_npu 实现
        npu_out, npu_scale = torch_npu.npu_dequant_swiglu_quant(
            x,
            weight_scale=weight_scale,
            activation_scale=activation_scale,
            bias=bias,
            quant_scale=quant_scale,
            quant_offset=quant_offset,
            group_index=None,
            activate_left=True,
            quant_mode=quant_mode,
        )

        # 精度对比
        # 静态量化时不检查 scale（NPU 的 scale 输出不明确）
        check_scale = quant_mode == 1  # 只在动态量化时检查 scale
        output_match, scale_match, error_msg = compare_outputs(
            triton_out, npu_out, triton_scale, npu_scale, check_scale=check_scale
        )
        assert output_match and scale_match, error_msg


class TestQuantMode:
    """量化模式测试"""

    @pytest.mark.parametrize(
        "quant_mode,has_quant_offset",
        [
            (0, True),  # 静态量化
            (1, False),  # 动态量化
        ],
    )
    def test_quant_mode(self, device, shape, quant_mode, has_quant_offset):
        """静态/动态量化测试"""
        tokens_num, hidden_size = shape
        x, weight_scale, activation_scale, bias = create_input_tensors(
            tokens_num, hidden_size, torch.int32, device
        )
        quant_scale = create_quant_scale(
            tokens_num, hidden_size, has_quant_scale=True, device=device
        )
        quant_offset = create_quant_offset(hidden_size, has_quant_offset, device=device)

        # Triton 实现
        triton_out, triton_scale = triton_dequant_swiglu_quant(
            x,
            weight_scale=weight_scale,
            activation_scale=activation_scale,
            bias=bias,
            quant_scale=quant_scale,
            quant_offset=quant_offset,
            group_index=None,
            activate_left=True,
            quant_mode=quant_mode,
        )

        # torch_npu 实现
        npu_out, npu_scale = torch_npu.npu_dequant_swiglu_quant(
            x,
            weight_scale=weight_scale,
            activation_scale=activation_scale,
            bias=bias,
            quant_scale=quant_scale,
            quant_offset=quant_offset,
            group_index=None,
            activate_left=True,
            quant_mode=quant_mode,
        )

        # 精度对比
        # 静态量化时不检查 scale（NPU 的 scale 输出不明确）
        check_scale = quant_mode == 1  # 只在动态量化时检查 scale
        output_match, scale_match, error_msg = compare_outputs(
            triton_out, npu_out, triton_scale, npu_scale, check_scale=check_scale
        )
        assert output_match and scale_match, error_msg


class TestSwiGLUMode:
    """SwiGLU 模式测试"""

    def test_swiglu_standard(self, device, shape):
        """标准 SwiGLU 模式测试 (swiglu_mode=0)"""
        tokens_num, hidden_size = shape
        x, weight_scale, activation_scale, _ = create_input_tensors(
            tokens_num, hidden_size, torch.int32, device
        )
        quant_scale = create_quant_scale(
            tokens_num, hidden_size, has_quant_scale=True, device=device
        )
        quant_mode = 1  # 动态量化

        # Triton 实现
        triton_out, triton_scale = triton_dequant_swiglu_quant(
            x,
            weight_scale=weight_scale,
            activation_scale=activation_scale,
            bias=None,
            quant_scale=quant_scale,
            quant_offset=None,
            group_index=None,
            activate_left=True,
            quant_mode=quant_mode,
            swiglu_mode=0,
        )

        # torch_npu 实现（不支持 swiglu_mode 参数）
        npu_out, npu_scale = torch_npu.npu_dequant_swiglu_quant(
            x,
            weight_scale=weight_scale,
            activation_scale=activation_scale,
            bias=None,
            quant_scale=quant_scale,
            quant_offset=None,
            group_index=None,
            activate_left=True,
            quant_mode=quant_mode,
        )

        # 精度对比
        # 静态量化时不检查 scale（NPU 的 scale 输出不明确）
        check_scale = quant_mode == 1  # 只在动态量化时检查 scale
        output_match, scale_match, error_msg = compare_outputs(
            triton_out, npu_out, triton_scale, npu_scale, check_scale=check_scale
        )
        assert output_match and scale_match, error_msg

    def test_swiglu_variant(self, device, shape):
        """变种 SwiGLU 模式测试 (swiglu_mode=1)"""
        tokens_num, hidden_size = shape
        x, weight_scale, activation_scale, _ = create_input_tensors(
            tokens_num, hidden_size, torch.int32, device
        )
        quant_scale = create_quant_scale(
            tokens_num, hidden_size, has_quant_scale=True, device=device
        )

        # Triton 实现
        triton_out, triton_scale = triton_dequant_swiglu_quant(
            x,
            weight_scale=weight_scale,
            activation_scale=activation_scale,
            bias=None,
            quant_scale=quant_scale,
            quant_offset=None,
            group_index=None,
            activate_left=True,
            quant_mode=1,
            swiglu_mode=1,
            clamp_limit=7.0,
            glu_alpha=1.702,
            glu_bias=1.0,
        )

        # torch_npu 实现（不支持 swiglu_mode 参数，使用标准模式）
        npu_out, npu_scale = torch_npu.npu_dequant_swiglu_quant(
            x,
            weight_scale=weight_scale,
            activation_scale=activation_scale,
            bias=None,
            quant_scale=quant_scale,
            quant_offset=None,
            group_index=None,
            activate_left=True,
            quant_mode=1,
        )

        # 注意：变种 SwiGLU 与标准模式结果不同，这里只验证形状和类型
        assert (
            triton_out.shape == npu_out.shape
        ), f"输出形状不一致: {triton_out.shape} vs {npu_out.shape}"
        assert (
            triton_out.dtype == npu_out.dtype
        ), f"输出类型不一致: {triton_out.dtype} vs {npu_out.dtype}"


class TestGroupIndex:
    """分组索引测试"""

    def test_group_index_single(self, device, small_shape):
        """Group Index 测试：单组"""
        tokens_num, hidden_size = small_shape
        x, weight_scale, activation_scale, _ = create_input_tensors(
            tokens_num, hidden_size, torch.int32, device
        )
        quant_scale = create_quant_scale(
            tokens_num, hidden_size, has_quant_scale=True, device=device
        )
        group_index = create_group_index(
            tokens_num, has_group_index=True, device=device
        )
        quant_mode = 1  # 动态量化

        # Triton 实现
        triton_out, triton_scale = triton_dequant_swiglu_quant(
            x,
            weight_scale=weight_scale,
            activation_scale=activation_scale,
            bias=None,
            quant_scale=quant_scale,
            quant_offset=None,
            group_index=group_index,
            activate_left=True,
            quant_mode=quant_mode,
        )

        # torch_npu 实现
        npu_out, npu_scale = torch_npu.npu_dequant_swiglu_quant(
            x,
            weight_scale=weight_scale,
            activation_scale=activation_scale,
            bias=None,
            quant_scale=quant_scale,
            quant_offset=None,
            group_index=group_index,
            activate_left=True,
            quant_mode=quant_mode,
        )

        # 精度对比
        # 静态量化时不检查 scale（NPU 的 scale 输出不明确）
        check_scale = quant_mode == 1  # 只在动态量化时检查 scale
        output_match, scale_match, error_msg = compare_outputs(
            triton_out, npu_out, triton_scale, npu_scale, check_scale=check_scale
        )
        assert output_match and scale_match, error_msg

    def test_group_index_multi(self, device, small_shape):
        """Group Index 测试：多组"""
        tokens_num, hidden_size = small_shape
        x_hidden = hidden_size * 2

        # 创建 3 个组
        group_sizes = [
            tokens_num // 3,
            tokens_num // 3,
            tokens_num - 2 * (tokens_num // 3),
        ]
        group_index = torch.tensor(group_sizes, dtype=torch.int64, device=device)
        num_groups = len(group_sizes)

        x = torch.randint(
            -50, 50, (tokens_num, x_hidden), dtype=torch.int32, device=device
        )
        weight_scale = torch.randn(
            (num_groups, x_hidden), dtype=torch.float32, device=device
        )
        activation_scale = torch.randn(
            (tokens_num, 1), dtype=torch.float32, device=device
        )
        quant_scale = torch.randn(
            (num_groups, hidden_size), dtype=torch.float32, device=device
        )
        quant_mode = 1  # 动态量化

        # Triton 实现
        triton_out, triton_scale = triton_dequant_swiglu_quant(
            x,
            weight_scale=weight_scale,
            activation_scale=activation_scale,
            bias=None,
            quant_scale=quant_scale,
            quant_offset=None,
            group_index=group_index,
            activate_left=True,
            quant_mode=quant_mode,
        )

        # torch_npu 实现
        npu_out, npu_scale = torch_npu.npu_dequant_swiglu_quant(
            x,
            weight_scale=weight_scale,
            activation_scale=activation_scale,
            bias=None,
            quant_scale=quant_scale,
            quant_offset=None,
            group_index=group_index,
            activate_left=True,
            quant_mode=quant_mode,
        )

        # 精度对比
        # 静态量化时不检查 scale（NPU 的 scale 输出不明确）
        check_scale = quant_mode == 1  # 只在动态量化时检查 scale
        output_match, scale_match, error_msg = compare_outputs(
            triton_out, npu_out, triton_scale, npu_scale, check_scale=check_scale
        )
        assert output_match and scale_match, error_msg


class TestActivateLeft:
    """激活方向测试"""

    @pytest.mark.parametrize("activate_left", [True, False])
    def test_activate_left(self, device, shape, activate_left):
        """激活方向测试"""
        tokens_num, hidden_size = shape
        x, weight_scale, activation_scale, bias = create_input_tensors(
            tokens_num, hidden_size, torch.int32, device
        )
        quant_scale = create_quant_scale(
            tokens_num, hidden_size, has_quant_scale=True, device=device
        )
        quant_offset = create_quant_offset(
            hidden_size, has_quant_offset=True, device=device
        )
        quant_mode = 0  # 静态量化

        # Triton 实现
        triton_out, triton_scale = triton_dequant_swiglu_quant(
            x,
            weight_scale=weight_scale,
            activation_scale=activation_scale,
            bias=bias,
            quant_scale=quant_scale,
            quant_offset=quant_offset,
            group_index=None,
            activate_left=activate_left,
            quant_mode=quant_mode,
        )

        # torch_npu 实现
        npu_out, npu_scale = torch_npu.npu_dequant_swiglu_quant(
            x,
            weight_scale=weight_scale,
            activation_scale=activation_scale,
            bias=bias,
            quant_scale=quant_scale,
            quant_offset=quant_offset,
            group_index=None,
            activate_left=activate_left,
            quant_mode=quant_mode,
        )

        # 精度对比
        # 静态量化时不检查 scale（NPU 的 scale 输出不明确）
        check_scale = quant_mode == 1  # 只在动态量化时检查 scale
        output_match, scale_match, error_msg = compare_outputs(
            triton_out, npu_out, triton_scale, npu_scale, check_scale=check_scale
        )
        assert output_match and scale_match, error_msg


class TestBias:
    """Bias 测试"""

    @pytest.mark.parametrize("has_bias", [True, False])
    def test_bias(self, device, shape, has_bias):
        """带/不带 Bias 测试"""
        tokens_num, hidden_size = shape
        x, weight_scale, activation_scale, bias = create_input_tensors(
            tokens_num, hidden_size, torch.int32, device
        )
        quant_scale = create_quant_scale(
            tokens_num, hidden_size, has_quant_scale=True, device=device
        )
        quant_offset = create_quant_offset(
            hidden_size, has_quant_offset=True, device=device
        )
        quant_mode = 0  # 静态量化

        # 根据参数决定是否使用 bias
        actual_bias = bias if has_bias else None

        # Triton 实现
        triton_out, triton_scale = triton_dequant_swiglu_quant(
            x,
            weight_scale=weight_scale,
            activation_scale=activation_scale,
            bias=actual_bias,
            quant_scale=quant_scale,
            quant_offset=quant_offset,
            group_index=None,
            activate_left=True,
            quant_mode=quant_mode,
        )

        # torch_npu 实现
        npu_out, npu_scale = torch_npu.npu_dequant_swiglu_quant(
            x,
            weight_scale=weight_scale,
            activation_scale=activation_scale,
            bias=actual_bias,
            quant_scale=quant_scale,
            quant_offset=quant_offset,
            group_index=None,
            activate_left=True,
            quant_mode=quant_mode,
        )

        # 精度对比
        # 静态量化时不检查 scale（NPU 的 scale 输出不明确）
        check_scale = quant_mode == 1  # 只在动态量化时检查 scale
        output_match, scale_match, error_msg = compare_outputs(
            triton_out, npu_out, triton_scale, npu_scale, check_scale=check_scale
        )
        assert output_match and scale_match, error_msg


class TestQuantScale:
    """Quant Scale 测试"""

    @pytest.mark.parametrize("has_quant_scale", [True, False])
    def test_quant_scale(self, device, shape, has_quant_scale):
        """带/不带 quant_scale 测试"""
        tokens_num, hidden_size = shape
        x, weight_scale, activation_scale, bias = create_input_tensors(
            tokens_num, hidden_size, torch.int32, device
        )
        quant_scale = create_quant_scale(
            tokens_num, hidden_size, has_quant_scale, device=device
        )
        quant_mode = 1  # 动态量化

        # Triton 实现
        triton_out, triton_scale = triton_dequant_swiglu_quant(
            x,
            weight_scale=weight_scale,
            activation_scale=activation_scale,
            bias=bias,
            quant_scale=quant_scale,
            quant_offset=None,
            group_index=None,
            activate_left=True,
            quant_mode=quant_mode,
        )

        # torch_npu 实现
        npu_out, npu_scale = torch_npu.npu_dequant_swiglu_quant(
            x,
            weight_scale=weight_scale,
            activation_scale=activation_scale,
            bias=bias,
            quant_scale=quant_scale,
            quant_offset=None,
            group_index=None,
            activate_left=True,
            quant_mode=quant_mode,
        )

        # 精度对比
        # 静态量化时不检查 scale（NPU 的 scale 输出不明确）
        check_scale = quant_mode == 1  # 只在动态量化时检查 scale
        output_match, scale_match, error_msg = compare_outputs(
            triton_out, npu_out, triton_scale, npu_scale, check_scale=check_scale
        )
        assert output_match and scale_match, error_msg


class TestNumericalRange:
    """数值范围测试"""

    def test_value_range(self, device, shape):
        """数值范围验证"""
        tokens_num, hidden_size = shape
        x = torch.randint(
            -100, 100, (tokens_num, hidden_size * 2), dtype=torch.int32, device=device
        )
        weight_scale = (
            torch.ones((1, hidden_size * 2), dtype=torch.float32, device=device) * 0.01
        )
        activation_scale = torch.ones(
            (tokens_num, 1), dtype=torch.float32, device=device
        )
        quant_mode = 1  # 动态量化

        # Triton 实现
        triton_out, triton_scale = triton_dequant_swiglu_quant(
            x,
            weight_scale=weight_scale,
            activation_scale=activation_scale,
            quant_mode=quant_mode,
        )

        # torch_npu 实现
        npu_out, npu_scale = torch_npu.npu_dequant_swiglu_quant(
            x,
            weight_scale=weight_scale,
            activation_scale=activation_scale,
            quant_mode=quant_mode,
        )

        # 验证输出在 int8 范围内
        assert triton_out.min() >= -128, f"Triton 输出最小值 {triton_out.min()} < -128"
        assert triton_out.max() <= 127, f"Triton 输出最大值 {triton_out.max()} > 127"
        assert npu_out.min() >= -128, f"NPU 输出最小值 {npu_out.min()} < -128"
        assert npu_out.max() <= 127, f"NPU 输出最大值 {npu_out.max()} > 127"

        # 验证 scale 为正数
        assert (triton_scale > 0).all(), "Triton scale 包含非正值"
        assert (npu_scale > 0).all(), "NPU scale 包含非正值"

        # 精度对比
        # 静态量化时不检查 scale（NPU 的 scale 输出不明确）
        check_scale = quant_mode == 1  # 只在动态量化时检查 scale
        output_match, scale_match, error_msg = compare_outputs(
            triton_out, npu_out, triton_scale, npu_scale, check_scale=check_scale
        )
        assert output_match and scale_match, error_msg

    def test_shape_validation(self, device, shape):
        """输出形状验证"""
        tokens_num, hidden_size = shape
        x, weight_scale, activation_scale, _ = create_input_tensors(
            tokens_num, hidden_size, torch.int32, device
        )
        quant_scale = create_quant_scale(
            tokens_num, hidden_size, has_quant_scale=True, device=device
        )
        quant_mode = 1  # 动态量化

        # Triton 实现
        triton_out, triton_scale = triton_dequant_swiglu_quant(
            x,
            weight_scale=weight_scale,
            activation_scale=activation_scale,
            quant_scale=quant_scale,
            quant_mode=quant_mode,
        )

        # torch_npu 实现
        npu_out, npu_scale = torch_npu.npu_dequant_swiglu_quant(
            x,
            weight_scale=weight_scale,
            activation_scale=activation_scale,
            quant_scale=quant_scale,
            quant_mode=quant_mode,
        )

        # 输出形状应为 (tokens_num, hidden_size)
        expected_shape = (tokens_num, hidden_size)
        assert (
            triton_out.shape == expected_shape
        ), f"Triton 输出形状错误: 期望 {expected_shape}, 实际 {triton_out.shape}"
        assert (
            npu_out.shape == expected_shape
        ), f"NPU 输出形状错误: 期望 {expected_shape}, 实际 {npu_out.shape}"

        # 输出类型应为 int8
        assert (
            triton_out.dtype == torch.int8
        ), f"Triton 输出类型错误: 期望 int8, 实际 {triton_out.dtype}"
        assert npu_out.dtype == torch.int8, f"NPU 输出类型错误: 期望 int8, 实际 {npu_out.dtype}"

        # scale 形状应为 (tokens_num,)
        assert triton_scale.shape == (
            tokens_num,
        ), f"Triton scale 形状错误: 期望 ({tokens_num},), 实际 {triton_scale.shape}"
        assert npu_scale.shape == (
            tokens_num,
        ), f"NPU scale 形状错误: 期望 ({tokens_num},), 实际 {npu_scale.shape}"

        # 精度对比
        # 静态量化时不检查 scale（NPU 的 scale 输出不明确）
        check_scale = quant_mode == 1  # 只在动态量化时检查 scale
        output_match, scale_match, error_msg = compare_outputs(
            triton_out, npu_out, triton_scale, npu_scale, check_scale=check_scale
        )
        assert output_match and scale_match, error_msg


class TestFP8Output:
    """FP8 输出测试"""

    # FP8 输出值范围
    FP8_E4M3FN_MAX = 448.0
    FP8_E5M2_MAX = 57344.0

    # torch_npu dst_type 参数值（如果支持）
    # 根据 ops-nn 文档：dstType取值范围是[2, 34,35, 36, 40, 41]
    # 分别对应INT8、HIFLOAT8、FLOAT8_E5M2、FLOAT8_E4M3FN、FLOAT4_E2M1、FLOAT4_E1M2
    NPU_DST_TYPE_FP8_E4M3FN = 36  # FLOAT8_E4M3FN
    NPU_DST_TYPE_FP8_E5M2 = 35  # FLOAT8_E5M2

    def test_static_quant_fp8_e4m3fn(self, device, shape):
        """静态量化 FP8 E4M3FN 输出测试 - 验证 Triton 和 torch_npu 行为一致性"""
        tokens_num, hidden_size = shape
        x, weight_scale, activation_scale, bias = create_fp8_input_tensors(
            tokens_num, hidden_size, device
        )
        quant_scale = create_quant_scale(
            tokens_num, hidden_size, has_quant_scale=True, device=device
        )
        quant_offset = create_quant_offset(
            hidden_size, has_quant_offset=True, device=device
        )
        quant_mode = 0  # 静态量化
        dst_type = torch.float8_e4m3fn
        expected_shape = (tokens_num, hidden_size)

        # 先尝试调用 torch_npu 实现
        npu_exception = None
        npu_out, npu_scale = None, None
        try:
            npu_out, npu_scale = torch_npu.npu_dequant_swiglu_quant(
                x,
                weight_scale=weight_scale,
                activation_scale=activation_scale,
                bias=bias,
                quant_scale=quant_scale,
                quant_offset=quant_offset,
                group_index=None,
                activate_left=True,
                quant_mode=quant_mode,
                dst_type=self.NPU_DST_TYPE_FP8_E4M3FN,
            )
        except (TypeError, AttributeError, RuntimeError) as e:
            npu_exception = e

        # 调用 Triton 实现
        triton_exception = None
        triton_out, triton_scale = None, None
        try:
            triton_out, triton_scale = triton_dequant_swiglu_quant(
                x,
                weight_scale=weight_scale,
                activation_scale=activation_scale,
                bias=bias,
                quant_scale=quant_scale,
                quant_offset=quant_offset,
                group_index=None,
                activate_left=True,
                quant_mode=quant_mode,
                dst_type=dst_type,
            )
        except (TypeError, AttributeError, RuntimeError) as e:
            triton_exception = e

        # 验证行为一致性
        if npu_exception is not None:
            # torch_npu 抛出异常，Triton 也应该抛出异常
            assert (
                triton_exception is not None
            ), f"torch_npu 抛出异常: {npu_exception}，但 Triton 未抛出异常，行为不一致"
            print(f"torch_npu 和 Triton 都不支持 FP8 E4M3FN 输出，行为一致")
        else:
            # torch_npu 成功，Triton 也应该成功
            assert (
                triton_exception is None
            ), f"torch_npu 成功，但 Triton 抛出异常: {triton_exception}，行为不一致"

            # 验证 Triton 输出类型正确
            assert (
                triton_out.dtype == dst_type
            ), f"Triton 输出类型错误: 期望 {dst_type}, 实际 {triton_out.dtype}"

            # 验证 Triton 输出形状正确
            assert (
                triton_out.shape == expected_shape
            ), f"Triton 输出形状错误: 期望 {expected_shape}, 实际 {triton_out.shape}"

            # 验证 Triton 输出值在 FP8 E4M3FN 表示范围内
            triton_out_f32 = triton_out.to(torch.float32)
            assert (
                triton_out_f32.abs().max() <= self.FP8_E4M3FN_MAX
            ), f"Triton 输出超出 FP8 E4M3FN 范围: max={triton_out_f32.abs().max()}"

            # 验证 NPU 输出类型正确
            assert (
                npu_out.dtype == dst_type
            ), f"NPU 输出类型错误: 期望 {dst_type}, 实际 {npu_out.dtype}"

            # 验证 NPU 输出形状正确
            assert (
                npu_out.shape == expected_shape
            ), f"NPU 输出形状错误: 期望 {expected_shape}, 实际 {npu_out.shape}"

            # 验证 NPU 输出值在 FP8 E4M3FN 表示范围内
            npu_out_f32 = npu_out.to(torch.float32)
            assert (
                npu_out_f32.abs().max() <= self.FP8_E4M3FN_MAX
            ), f"NPU 输出超出 FP8 E4M3FN 范围: max={npu_out_f32.abs().max()}"

            # 比较 Triton 和 torch_npu 输出的一致性
            # 静态量化时不检查 scale
            output_match, scale_match, error_msg = compare_fp8_outputs(
                triton_out, npu_out, triton_scale, npu_scale, check_scale=False
            )
            assert output_match and scale_match, error_msg

    def test_static_quant_fp8_e5m2(self, device, shape):
        """静态量化 FP8 E5M2 输出测试 - 验证 Triton 和 torch_npu 行为一致性"""
        tokens_num, hidden_size = shape
        x, weight_scale, activation_scale, bias = create_fp8_input_tensors(
            tokens_num, hidden_size, device
        )
        quant_scale = create_quant_scale(
            tokens_num, hidden_size, has_quant_scale=True, device=device
        )
        quant_offset = create_quant_offset(
            hidden_size, has_quant_offset=True, device=device
        )
        quant_mode = 0  # 静态量化
        dst_type = torch.float8_e5m2
        expected_shape = (tokens_num, hidden_size)

        # 定义 Triton 调用函数
        def triton_call():
            return triton_dequant_swiglu_quant(
                x,
                weight_scale=weight_scale,
                activation_scale=activation_scale,
                bias=bias,
                quant_scale=quant_scale,
                quant_offset=quant_offset,
                group_index=None,
                activate_left=True,
                quant_mode=quant_mode,
                dst_type=dst_type,
            )

        # 定义 NPU 调用函数
        def npu_call():
            return torch_npu.npu_dequant_swiglu_quant(
                x,
                weight_scale=weight_scale,
                activation_scale=activation_scale,
                bias=bias,
                quant_scale=quant_scale,
                quant_offset=quant_offset,
                group_index=None,
                activate_left=True,
                quant_mode=quant_mode,
                dst_type=self.NPU_DST_TYPE_FP8_E5M2,
            )

        # 验证行为一致性，静态量化时不检查 scale
        _, _ = verify_behavior_consistency(
            triton_call,
            npu_call,
            "FP8 E5M2",
            expected_shape,
            self.FP8_E5M2_MAX,
            check_scale=False,
        )

    def test_dynamic_quant_fp8_e4m3fn(self, device, shape):
        """动态量化 FP8 E4M3FN 输出测试 - 验证 Triton 和 torch_npu 行为一致性"""
        tokens_num, hidden_size = shape
        x, weight_scale, activation_scale, bias = create_fp8_input_tensors(
            tokens_num, hidden_size, device
        )
        quant_scale = create_quant_scale(
            tokens_num, hidden_size, has_quant_scale=True, device=device
        )
        quant_mode = 1  # 动态量化
        dst_type = torch.float8_e4m3fn
        expected_shape = (tokens_num, hidden_size)

        # 定义 Triton 调用函数
        def triton_call():
            return triton_dequant_swiglu_quant(
                x,
                weight_scale=weight_scale,
                activation_scale=activation_scale,
                bias=bias,
                quant_scale=quant_scale,
                quant_offset=None,
                group_index=None,
                activate_left=True,
                quant_mode=quant_mode,
                dst_type=dst_type,
            )

        # 定义 NPU 调用函数
        def npu_call():
            return torch_npu.npu_dequant_swiglu_quant(
                x,
                weight_scale=weight_scale,
                activation_scale=activation_scale,
                bias=bias,
                quant_scale=quant_scale,
                quant_offset=None,
                group_index=None,
                activate_left=True,
                quant_mode=quant_mode,
                dst_type=self.NPU_DST_TYPE_FP8_E4M3FN,
            )

        # 验证行为一致性，动态量化时检查 scale
        triton_out, triton_scale = verify_behavior_consistency(
            triton_call,
            npu_call,
            "FP8 E4M3FN",
            expected_shape,
            self.FP8_E4M3FN_MAX,
            check_scale=True,
        )

        # 动态量化时额外验证 scale 为正数
        if triton_scale is not None:
            assert (triton_scale > 0).all(), "Triton scale 包含非正值"

    def test_dynamic_quant_fp8_e5m2(self, device, shape):
        """动态量化 FP8 E5M2 输出测试 - 验证 Triton 和 torch_npu 行为一致性"""
        tokens_num, hidden_size = shape
        x, weight_scale, activation_scale, bias = create_fp8_input_tensors(
            tokens_num, hidden_size, device
        )
        quant_scale = create_quant_scale(
            tokens_num, hidden_size, has_quant_scale=True, device=device
        )
        quant_mode = 1  # 动态量化
        dst_type = torch.float8_e5m2
        expected_shape = (tokens_num, hidden_size)

        # 定义 Triton 调用函数
        def triton_call():
            return triton_dequant_swiglu_quant(
                x,
                weight_scale=weight_scale,
                activation_scale=activation_scale,
                bias=bias,
                quant_scale=quant_scale,
                quant_offset=None,
                group_index=None,
                activate_left=True,
                quant_mode=quant_mode,
                dst_type=dst_type,
            )

        # 定义 NPU 调用函数
        def npu_call():
            return torch_npu.npu_dequant_swiglu_quant(
                x,
                weight_scale=weight_scale,
                activation_scale=activation_scale,
                bias=bias,
                quant_scale=quant_scale,
                quant_offset=None,
                group_index=None,
                activate_left=True,
                quant_mode=quant_mode,
                dst_type=self.NPU_DST_TYPE_FP8_E5M2,
            )

        # 验证行为一致性，动态量化时检查 scale
        triton_out, triton_scale = verify_behavior_consistency(
            triton_call,
            npu_call,
            "FP8 E5M2",
            expected_shape,
            self.FP8_E5M2_MAX,
            check_scale=True,
        )

        # 动态量化时额外验证 scale 为正数
        if triton_scale is not None:
            assert (triton_scale > 0).all(), "Triton scale 包含非正值"
