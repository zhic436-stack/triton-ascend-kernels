"""
dequant_swiglu_quant 算子入口函数。
支持 INT32 和 BF16 输入，静态和动态量化，以及分组索引。
"""

import torch
import triton

# 支持两种导入方式
try:
    from .dequant_swiglu_quant_static_base import (
        dequant_swiglu_quant_static_kernel,
        dequant_swiglu_quant_static_wholerow_kernel,
    )
    from .dequant_swiglu_quant_dynamic_base import (
        dequant_swiglu_quant_dynamic_kernel,
        dequant_swiglu_quant_dynamic_wholerow_kernel,
    )
except ImportError:
    from dequant_swiglu_quant_static_base import (
        dequant_swiglu_quant_static_kernel,
        dequant_swiglu_quant_static_wholerow_kernel,
    )
    from dequant_swiglu_quant_dynamic_base import (
        dequant_swiglu_quant_dynamic_kernel,
        dequant_swiglu_quant_dynamic_wholerow_kernel,
    )

# half_cols <= 1024 → wholerow kernel（整行处理）；其他 → 原始分块 kernel
WHOLEROW_HALF_COLS_MAX = 2048


def _expand_group_scale(scale, group_index, n_rows):
    """
    将分组 scale 展开为逐行 scale。

    参数:
        scale: 分组 scale，形状为 [groupNum, ...]
        group_index: 分组索引，shape=[groupNum]，count 模式
        n_rows: 总行数

    返回:
        展开后的 scale，形状为 [n_rows, ...]
    """
    if scale is None or group_index is None or scale.shape[0] == 1:
        return scale

    # 计算每行的 group_id
    group_offsets = torch.cumsum(group_index, dim=0)
    row_to_group = torch.zeros(n_rows, dtype=torch.int64, device=scale.device)

    start = 0
    for group_id in range(len(group_index)):
        end = min(group_offsets[group_id].item(), n_rows)
        row_to_group[start:end] = group_id
        start = end

    # 使用 advanced indexing 展开 scale
    # scale: [groupNum, ...] -> [n_rows, ...]
    expanded_scale = scale[row_to_group]

    return expanded_scale


def dequant_swiglu_quant(
    x,
    *,
    weight_scale=None,
    activation_scale=None,
    bias=None,
    quant_scale=None,
    quant_offset=None,
    group_index=None,
    activate_left=False,
    quant_mode=0,
    swiglu_mode=0,
    clamp_limit=7.0,
    glu_alpha=1.702,
    glu_bias=1.0,
    dst_type=torch.int8,
    round_mode="rint",
):
    """
    反量化 + SwiGLU + 量化算子。

    参数:
        x: 输入张量，形状为 [TokensNum, 2H]，dtype 为 int32 或 bfloat16
        weight_scale: 权重反量化 scale，形状为 [groupNum, 2H]
        activation_scale: 激活反量化 scale，形状为 [TokensNum, 1]
        bias: 反量化的偏置张量
        quant_scale: 平滑量化 scale，形状为 [groupNum, H]
        quant_offset: 量化偏置
        group_index: 分组索引，用于分组量化，shape=[groupNum]，count 模式
        activate_left: 如果为 True，输出 = swish(A) * B；否则 A * swish(B)
        quant_mode: 0 表示静态量化，1 表示动态量化
        swiglu_mode: 0 表示标准 SwiGLU，1 表示变种 SwiGLU
        clamp_limit: 变种 SwiGLU 的 clamp 限制
        glu_alpha: 变种 SwiGLU 的 alpha 参数
        glu_bias: 变种 SwiGLU 的 bias 参数
        dst_type: 输出数据类型，支持 torch.int8, torch.float8_e4m3fn, torch.float8_e5m2
        round_mode: 舍入模式，支持 "rint"（四舍五入）, "floor"（向下取整）

    返回:
        output: 量化输出，形状为 [TokensNum, H]，dtype 由 dst_type 决定
        scale: 量化 scale，形状为 [TokensNum]，dtype 为 float32
    """
    # =========================================================================
    # 步骤 1: 输入验证
    # =========================================================================
    assert x.dim() == 2, "输入 x 必须是 2D"
    assert x.shape[-1] % 2 == 0, "x 的最后一维必须是偶数"

    # 验证输出类型
    supported_dst_types = (torch.int8, torch.float8_e4m3fn, torch.float8_e5m2)
    assert (
        dst_type in supported_dst_types
    ), f"dst_type 必须是 {supported_dst_types} 之一，但得到 {dst_type}"

    # 验证舍入模式
    supported_round_modes = ("rint", "floor")
    assert (
        round_mode in supported_round_modes
    ), f"round_mode 必须是 {supported_round_modes} 之一，但得到 {round_mode}"

    # 判断是否为 FP8 输出
    is_fp8_output = dst_type in (torch.float8_e4m3fn, torch.float8_e5m2)

    # 根据 dst_type 确定输出的 max_val（用于 clamp）和 FP8 类型标识
    # fp8_type: 0=E4M3FN, 1=E5M2
    if dst_type == torch.int8:
        max_val = 127.0
        fp8_type = 0
    elif dst_type == torch.float8_e4m3fn:
        max_val = 448.0  # FP8 E4M3FN 最大值为 448.0
        fp8_type = 0  # E4M3FN
    else:  # torch.float8_e5m2
        max_val = 57344.0  # FP8 E5M2 最大值为 57344.0
        fp8_type = 1  # E5M2

    # 将 round_mode 字符串转换为整数标识
    # round_mode_int: 0=rint, 1=floor
    round_mode_int = 0 if round_mode == "rint" else 1

    n_rows, n_cols = x.shape
    half_cols = n_cols // 2

    # 检查 dtype 约束
    if x.dtype == torch.int32:
        assert weight_scale is not None, "int32 输入必须提供 weight_scale"
        assert activation_scale is not None, "int32 输入必须提供 activation_scale"
    elif x.dtype == torch.bfloat16:
        assert weight_scale is None, "bfloat16 输入的 weight_scale 必须为 None"
        assert activation_scale is None, "bfloat16 输入的 activation_scale 必须为 None"
        assert bias is None, "bfloat16 输入的 bias 必须为 None"

    # 检查 group_index 约束
    if group_index is not None:
        assert quant_mode == 1, "group_index 仅支持动态量化 (quant_mode=1)"
        assert bias is None, "提供 group_index 时 bias 必须为 None"
        assert quant_offset is None, "提供 group_index 时 quant_offset 必须为 None"
        # 检查 group_index 求和不超过 n_rows
        group_sum = group_index.sum().item()
        assert (
            group_sum <= n_rows
        ), f"group_index 求和 ({group_sum}) 不能超过 TokensNum ({n_rows})"

    # =========================================================================
    # 步骤 2: Grid 配置优化（按核数分配）
    # =========================================================================
    # 获取 NPU 核数
    num_vector_cores = triton.runtime.driver.active.utils.get_device_properties("npu")[
        "num_vectorcore"
    ]

    # 计算每个核处理的行数（均匀分配，最后一个核可能较少）
    rows_per_core = triton.cdiv(n_rows, num_vector_cores)

    # =========================================================================
    # 步骤 3: 输出缓冲区分配
    # =========================================================================
    output = torch.empty((n_rows, half_cols), dtype=dst_type, device=x.device)
    scale = torch.empty((n_rows,), dtype=torch.float32, device=x.device)

    # 动态量化需要 swiglu_tmp 缓冲区暂存 SwiGLU 结果（原 kernel 和 wholerow 都需要）
    # 静态量化不需要中间缓冲区
    if quant_mode == 1:
        swiglu_tmp = torch.empty(
            (n_rows, half_cols), dtype=torch.float32, device=x.device
        )
    else:
        swiglu_tmp = None

    # =========================================================================
    # 步骤 4: 展开分组 scale
    # =========================================================================
    # 如果有分组 weight_scale，展开为 [n_rows, n_cols]
    weight_scale_expanded = _expand_group_scale(weight_scale, group_index, n_rows)

    # 如果有分组 quant_scale，展开为 [n_rows, half_cols]
    quant_scale_expanded = _expand_group_scale(quant_scale, group_index, n_rows)

    # 如果 weight_scale 是 [1, n_cols] 形状，squeeze 为 [n_cols]
    if (
        weight_scale_expanded is not None
        and weight_scale_expanded.dim() == 2
        and weight_scale_expanded.shape[0] == 1
    ):
        weight_scale_expanded = weight_scale_expanded.squeeze(0)

    # 如果 quant_scale 是 [1, half_cols] 形状，squeeze 为 [half_cols]
    if (
        quant_scale_expanded is not None
        and quant_scale_expanded.dim() == 2
        and quant_scale_expanded.shape[0] == 1
    ):
        quant_scale_expanded = quant_scale_expanded.squeeze(0)

    # =========================================================================
    # 步骤 5: 根据 quant_mode 调用对应的 kernel
    # =========================================================================
    # Grid 配置：按核数分配（programs数量等于核数）
    grid = (num_vector_cores,)

    # 处理 None 指针：Triton kernel 不能接受 None，需要创建占位张量
    has_weight_scale = weight_scale_expanded is not None
    has_activation_scale = activation_scale is not None
    has_bias = bias is not None
    has_quant_scale = quant_scale_expanded is not None
    has_quant_offset = quant_offset is not None

    # 判断 scale 是否按行变化
    weight_scale_per_row = (
        weight_scale_expanded is not None
        and weight_scale_expanded.dim() == 2
        and weight_scale_expanded.shape[0] == n_rows
    )
    quant_scale_per_row = (
        quant_scale_expanded is not None
        and quant_scale_expanded.dim() == 2
        and quant_scale_expanded.shape[0] == n_rows
    )

    # 判断 quant_scale 是否为标量模式（最后一维长度为 1）
    # NPU 标准实现：quantIsOne = (quantScaleColLen == 1)
    quant_scale_is_one = quant_scale is not None and quant_scale.shape[-1] == 1

    # 判断输入是否为 INT32 类型
    is_input_int32 = x.dtype == torch.int32

    # 创建占位张量（值不重要，因为 kernel 会根据标志位决定是否使用）
    dummy_weight_scale = torch.ones(n_cols, dtype=torch.float32, device=x.device)
    dummy_activation_scale = torch.ones(n_rows, 1, dtype=torch.float32, device=x.device)
    dummy_bias = torch.zeros(n_cols, dtype=torch.float32, device=x.device)
    dummy_quant_scale = torch.ones(half_cols, dtype=torch.float32, device=x.device)
    dummy_quant_offset = torch.zeros(half_cols, dtype=torch.float32, device=x.device)

    # 替换 None 为占位张量
    weight_scale_arg = weight_scale_expanded if has_weight_scale else dummy_weight_scale
    activation_scale_arg = (
        activation_scale if has_activation_scale else dummy_activation_scale
    )
    bias_arg = bias if has_bias else dummy_bias
    quant_scale_arg = quant_scale_expanded if has_quant_scale else dummy_quant_scale
    quant_offset_arg = quant_offset if has_quant_offset else dummy_quant_offset

    # 判断是否使用整行处理 kernel（half_cols <= 1024 且无分组索引）
    # 整行处理：一次性处理整行数据，无中间缓冲区（swiglu_tmp）
    use_wholerow = group_index is None and half_cols <= WHOLEROW_HALF_COLS_MAX

    # wholerow kernel 的 BLOCK_M：同时处理多行
    WHOLEROW_BLOCK_M = 4

    if quant_mode == 0:
        if use_wholerow:
            # 整行处理：BLOCK_M + HALF_COLS 作为 constexpr 参数传入
            dequant_swiglu_quant_static_wholerow_kernel[grid](
                x,
                output,
                scale,
                weight_scale_arg,
                activation_scale_arg,
                bias_arg,
                quant_scale_arg,
                quant_offset_arg,
                n_rows,
                n_cols,
                has_weight_scale,
                has_activation_scale,
                has_bias,
                has_quant_scale,
                has_quant_offset,
                weight_scale_per_row,
                quant_scale_per_row,
                quant_scale_is_one,
                is_input_int32,
                activate_left,
                swiglu_mode,
                clamp_limit,
                glu_alpha,
                glu_bias,
                is_fp8_output,
                fp8_type,
                max_val,
                round_mode_int,
                rows_per_core,
                WHOLEROW_BLOCK_M,  # BLOCK_M: 同时处理多行
                half_cols,  # HALF_COLS: constexpr
            )
        else:
            dequant_swiglu_quant_static_kernel[grid](
                x,
                output,
                scale,
                weight_scale_arg,
                activation_scale_arg,
                bias_arg,
                quant_scale_arg,
                quant_offset_arg,
                n_rows,
                n_cols,
                has_weight_scale,
                has_activation_scale,
                has_bias,
                has_quant_scale,
                has_quant_offset,
                weight_scale_per_row,
                quant_scale_per_row,
                quant_scale_is_one,
                is_input_int32,
                activate_left,
                swiglu_mode,
                clamp_limit,
                glu_alpha,
                glu_bias,
                is_fp8_output,
                fp8_type,
                max_val,
                round_mode_int,
                rows_per_core,
            )
    else:
        if use_wholerow:
            # 整行处理：无 swiglu_tmp，BLOCK_M + HALF_COLS 作为 constexpr 参数传入
            dequant_swiglu_quant_dynamic_wholerow_kernel[grid](
                x,
                output,
                scale,
                weight_scale_arg,
                activation_scale_arg,
                bias_arg,
                quant_scale_arg,
                n_rows,
                n_cols,
                has_weight_scale,
                has_activation_scale,
                has_bias,
                has_quant_scale,
                weight_scale_per_row,
                quant_scale_per_row,
                is_input_int32,
                activate_left,
                swiglu_mode,
                clamp_limit,
                glu_alpha,
                glu_bias,
                is_fp8_output,
                fp8_type,
                max_val,
                round_mode_int,
                rows_per_core,
                WHOLEROW_BLOCK_M,  # BLOCK_M: 同时处理多行
                half_cols,  # HALF_COLS: constexpr
            )
        else:
            dequant_swiglu_quant_dynamic_kernel[grid](
                x,
                swiglu_tmp,
                output,
                scale,
                weight_scale_arg,
                activation_scale_arg,
                bias_arg,
                quant_scale_arg,
                n_rows,
                n_cols,
                has_weight_scale,
                has_activation_scale,
                has_bias,
                has_quant_scale,
                weight_scale_per_row,
                quant_scale_per_row,
                is_input_int32,
                activate_left,
                swiglu_mode,
                clamp_limit,
                glu_alpha,
                glu_bias,
                is_fp8_output,
                fp8_type,
                max_val,
                round_mode_int,
                rows_per_core,
            )

    # =========================================================================
    # 步骤 6: 返回结果
    # =========================================================================
    return output, scale
