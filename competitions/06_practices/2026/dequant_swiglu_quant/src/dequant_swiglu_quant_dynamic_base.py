"""
dequant_swiglu_quant 动态量化基础实现。
两阶段处理：第一阶段计算 SwiGLU 并求 ReduceMax，第二阶段使用 scale 进行量化。
支持 Triton-Ascend 自动寻优（BLOCK_M / BLOCK_N）。
"""

import triton
import triton.language as tl
import triton.backends.ascend.runtime  # 启用 Ascend autotune 扩展


# ============================================================================
# 辅助函数
# ============================================================================


@triton.jit
def sigmoid_kernel(x):
    """计算 sigmoid 函数。"""
    return 1.0 / (1.0 + tl.exp(-x))


@triton.jit
def swish_kernel(x):
    """计算 swish 激活函数: x * sigmoid(x)。"""
    return x * sigmoid_kernel(x)


@triton.jit
def rint_kernel(x):
    """银行家舍入（round half to even），匹配 NPU 的 CAST_RINT。"""
    floor_x = tl.floor(x)
    frac = x - floor_x
    # 检查是否恰好是 x.5（使用容差比较避免浮点精度问题）
    is_half = tl.abs(frac - 0.5) < 1e-6
    # 如果是 x.5，舍入到最近的偶数
    floor_int = floor_x.to(tl.int32)
    is_even = (floor_int & 1) == 0
    # x.5 时：floor 是偶数则舍入到 floor，floor 是奇数则舍入到 floor+1
    result = tl.where(is_half & is_even, floor_x, floor_x + 1.0)
    # 非 x.5 时：标准四舍五入
    result = tl.where(is_half, result, tl.where(frac >= 0.5, floor_x + 1.0, floor_x))
    return result


# ============================================================================
# 动态量化 kernel（支持自动寻优 BLOCK_M / BLOCK_N）
# ============================================================================


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 2, "BLOCK_N": 4096}),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 512}),
    ],
    key=["n_rows", "n_cols"],
)
@triton.jit
def dequant_swiglu_quant_dynamic_kernel(
    x_ptr,
    swiglu_tmp_ptr,
    output_ptr,
    scale_ptr,
    weight_scale_ptr,
    activation_scale_ptr,
    bias_ptr,
    quant_scale_ptr,
    n_rows,
    n_cols,
    has_weight_scale,
    has_activation_scale,
    has_bias,
    has_quant_scale,
    weight_scale_per_row: tl.constexpr,
    quant_scale_per_row: tl.constexpr,
    is_int32_input: tl.constexpr,
    activate_left: tl.constexpr,
    swiglu_mode: tl.constexpr,
    clamp_limit,
    glu_alpha,
    glu_bias,
    is_fp8_output: tl.constexpr,
    fp8_type: tl.constexpr,
    max_val,
    round_mode: tl.constexpr,
    rows_per_core: tl.constexpr,  # 新增：每个核处理的行数
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    动态量化的 dequant + swiglu + quant kernel。
    两阶段处理：
    1. 第一阶段：dequant → swiglu → 计算 ReduceMax（每行最大绝对值）
    2. 第二阶段：使用 scale 进行量化

    参数:
        x_ptr: 输入数据指针
        swiglu_tmp_ptr: SwiGLU 结果暂存指针（用于两阶段处理）
        output_ptr: 输出数据指针
        scale_ptr: 动态 scale 输出指针
        weight_scale_ptr: 权重 scale 指针
        activation_scale_ptr: 激活 scale 指针
        bias_ptr: 偏置指针
        quant_scale_ptr: 量化 scale 指针（在 SwiGLU 计算时应用）
        n_rows: 行数
        n_cols: 列数
        has_weight_scale: 是否有权重 scale
        has_activation_scale: 是否有激活 scale
        has_bias: 是否有偏置
        has_quant_scale: 是否有量化 scale
        weight_scale_per_row: weight_scale 是否按行变化
        quant_scale_per_row: quant_scale 是否按行变化
        is_int32_input: 输入是否为 INT32
        activate_left: 是否激活左侧
        swiglu_mode: SwiGLU 模式（0=标准，1=变种）
        clamp_limit: clamp 限制值
        glu_alpha: GLU alpha 参数
        glu_bias: GLU bias 参数
        is_fp8_output: 是否为 FP8 输出
        max_val: 输出最大值（INT8=127.0, FP8_E4M3FN=448.0, FP8_E5M2=57344.0）
        round_mode: 舍入模式（0=rint, 1=floor）
        BLOCK_M: 行块大小
        BLOCK_N: 列块大小
    """
    pid = tl.program_id(0)  # 1D grid

    # 计算当前 program 的行范围
    program_start_row = pid * rows_per_core
    program_end_row = tl.minimum(program_start_row + rows_per_core, n_rows)

    half_cols = n_cols // 2

    # =========================================================================
    # 外层循环：按 BLOCK_M 处理多行
    # =========================================================================
    for block_m_offset in range(0, rows_per_core, BLOCK_M):
        # 计算当前 BLOCK_M 的行
        rows = program_start_row + block_m_offset + tl.arange(0, BLOCK_M)

        # 双重保护：
        # 1. rows < program_end_row：避免读到下一个 program 的内容
        # 2. rows < n_rows：避免超出总行数
        row_mask = (rows < program_end_row) & (rows < n_rows)

        # =========================================================================
        # 第一阶段：dequant → swiglu → 计算 ReduceMax
        # =========================================================================

        max_vals = tl.zeros([BLOCK_M], dtype=tl.float32)

        # 预加载 activation_scale
        if has_activation_scale:
            activation_scale = tl.load(
                activation_scale_ptr + rows[:, None], mask=row_mask[:, None], other=1.0
            )
        else:
            activation_scale = tl.full([BLOCK_M, 1], 1.0, dtype=tl.float32)

        for col_start in range(0, half_cols, BLOCK_N):
            cols = col_start + tl.arange(0, BLOCK_N)
            col_mask = cols < half_cols
            mask = row_mask[:, None] & col_mask[None, :]

            if swiglu_mode == 0:  # 标准 SwiGLU
                # 加载并反量化 A = x[:, :H/2]
                a_offsets = rows[:, None] * n_cols + cols[None, :]
                if is_int32_input:
                    # INT32: 加载并转 float32
                    a_raw = tl.load(x_ptr + a_offsets, mask=mask, other=0)
                    a = a_raw.to(tl.float32)
                else:
                    # BF16: 加载并转 float32
                    a = tl.load(x_ptr + a_offsets, mask=mask, other=0.0).to(tl.float32)

                # 加载 bias 并加到 a 上
                # 对于 INT32: bias 在转换前加，所以需要先转 float32 再加
                # 对于 BF16: bias 在转换后加，直接加
                if has_bias:
                    if is_int32_input:
                        bias_a_raw = tl.load(
                            bias_ptr + cols[None, :], mask=col_mask[None, :], other=0
                        )
                        a = a + bias_a_raw.to(tl.float32)
                    else:
                        bias_a = tl.load(
                            bias_ptr + cols[None, :], mask=col_mask[None, :], other=0.0
                        )
                        a = a + bias_a

                # 应用 weight_scale、activation_scale 到 A
                if has_weight_scale:
                    if weight_scale_per_row:
                        ws_offsets = rows[:, None] * n_cols + cols[None, :]
                        weight_scale_a = tl.load(
                            weight_scale_ptr + ws_offsets, mask=mask, other=1.0
                        )
                    else:
                        weight_scale_a = tl.load(
                            weight_scale_ptr + cols[None, :],
                            mask=col_mask[None, :],
                            other=1.0,
                        )
                    a = a * weight_scale_a

                if has_activation_scale:
                    a = a * activation_scale

                # 加载并反量化 B = x[:, H/2:]
                b_offsets = rows[:, None] * n_cols + (cols[None, :] + half_cols)
                if is_int32_input:
                    # INT32: 加载并转 float32
                    b_raw = tl.load(x_ptr + b_offsets, mask=mask, other=0)
                    b = b_raw.to(tl.float32)
                else:
                    # BF16: 加载并转 float32
                    b = tl.load(x_ptr + b_offsets, mask=mask, other=0.0).to(tl.float32)

                # 加载 bias 并加到 b 上
                if has_bias:
                    if is_int32_input:
                        bias_b_raw = tl.load(
                            bias_ptr + (cols[None, :] + half_cols),
                            mask=col_mask[None, :],
                            other=0,
                        )
                        b = b + bias_b_raw.to(tl.float32)
                    else:
                        bias_b = tl.load(
                            bias_ptr + (cols[None, :] + half_cols),
                            mask=col_mask[None, :],
                            other=0.0,
                        )
                        b = b + bias_b

                # 应用 weight_scale、activation_scale 到 B
                if has_weight_scale:
                    if weight_scale_per_row:
                        ws_offsets = rows[:, None] * n_cols + (
                            cols[None, :] + half_cols
                        )
                        weight_scale_b = tl.load(
                            weight_scale_ptr + ws_offsets, mask=mask, other=1.0
                        )
                    else:
                        weight_scale_b = tl.load(
                            weight_scale_ptr + (cols[None, :] + half_cols),
                            mask=col_mask[None, :],
                            other=1.0,
                        )
                    b = b * weight_scale_b

                if has_activation_scale:
                    b = b * activation_scale

                # 计算 SwiGLU
                if activate_left:
                    swiglu_out = swish_kernel(a) * b
                else:
                    swiglu_out = a * swish_kernel(b)

            else:  # 变种 SwiGLU（奇偶交错）
                # 加载并反量化 x_even
                even_offsets = rows[:, None] * n_cols + (2 * cols[None, :])
                if is_int32_input:
                    # INT32: 加载并转 float32
                    x_even_raw = tl.load(x_ptr + even_offsets, mask=mask, other=0)
                    x_even = x_even_raw.to(tl.float32)
                else:
                    # BF16: 加载并转 float32
                    x_even = tl.load(x_ptr + even_offsets, mask=mask, other=0.0).to(
                        tl.float32
                    )

                # 加载 bias 并加到 x_even 上
                if has_bias:
                    if is_int32_input:
                        bias_even_raw = tl.load(
                            bias_ptr + (2 * cols[None, :]),
                            mask=col_mask[None, :],
                            other=0,
                        )
                        x_even = x_even + bias_even_raw.to(tl.float32)
                    else:
                        bias_even = tl.load(
                            bias_ptr + (2 * cols[None, :]),
                            mask=col_mask[None, :],
                            other=0.0,
                        )
                        x_even = x_even + bias_even

                # 应用 weight_scale、activation_scale 到 x_even
                if has_weight_scale:
                    if weight_scale_per_row:
                        ws_offsets = rows[:, None] * n_cols + (2 * cols[None, :])
                        weight_scale_even = tl.load(
                            weight_scale_ptr + ws_offsets, mask=mask, other=1.0
                        )
                    else:
                        weight_scale_even = tl.load(
                            weight_scale_ptr + (2 * cols[None, :]),
                            mask=col_mask[None, :],
                            other=1.0,
                        )
                    x_even = x_even * weight_scale_even

                if has_activation_scale:
                    x_even = x_even * activation_scale

                # 加载并反量化 x_odd
                odd_offsets = rows[:, None] * n_cols + (2 * cols[None, :] + 1)
                if is_int32_input:
                    # INT32: 加载并转 float32
                    x_odd_raw = tl.load(x_ptr + odd_offsets, mask=mask, other=0)
                    x_odd = x_odd_raw.to(tl.float32)
                else:
                    # BF16: 加载并转 float32
                    x_odd = tl.load(x_ptr + odd_offsets, mask=mask, other=0.0).to(
                        tl.float32
                    )

                # 加载 bias 并加到 x_odd 上
                if has_bias:
                    if is_int32_input:
                        bias_odd_raw = tl.load(
                            bias_ptr + (2 * cols[None, :] + 1),
                            mask=col_mask[None, :],
                            other=0,
                        )
                        x_odd = x_odd + bias_odd_raw.to(tl.float32)
                    else:
                        bias_odd = tl.load(
                            bias_ptr + (2 * cols[None, :] + 1),
                            mask=col_mask[None, :],
                            other=0.0,
                        )
                        x_odd = x_odd + bias_odd

                # 应用 weight_scale、activation_scale 到 x_odd
                if has_weight_scale:
                    if weight_scale_per_row:
                        ws_offsets = rows[:, None] * n_cols + (2 * cols[None, :] + 1)
                        weight_scale_odd = tl.load(
                            weight_scale_ptr + ws_offsets, mask=mask, other=1.0
                        )
                    else:
                        weight_scale_odd = tl.load(
                            weight_scale_ptr + (2 * cols[None, :] + 1),
                            mask=col_mask[None, :],
                            other=1.0,
                        )
                    x_odd = x_odd * weight_scale_odd

                if has_activation_scale:
                    x_odd = x_odd * activation_scale

                # 计算变种 SwiGLU
                x_glu = tl.minimum(x_even, clamp_limit)
                x_linear = tl.clamp(x_odd, -clamp_limit, clamp_limit)
                swish_out = x_glu * sigmoid_kernel(glu_alpha * x_glu)
                swiglu_out = swish_out * (x_linear + glu_bias)

            # 应用 quant_scale（如果存在）
            if has_quant_scale:
                if quant_scale_per_row:
                    qs_offsets = rows[:, None] * half_cols + cols[None, :]
                    quant_scale = tl.load(
                        quant_scale_ptr + qs_offsets, mask=mask, other=1.0
                    )
                else:
                    quant_scale = tl.load(
                        quant_scale_ptr + cols[None, :],
                        mask=col_mask[None, :],
                        other=1.0,
                    )
                swiglu_out = swiglu_out * quant_scale

            # 暂存 SwiGLU 结果（用于第二阶段）
            swiglu_offsets = rows[:, None] * half_cols + cols[None, :]
            tl.store(swiglu_tmp_ptr + swiglu_offsets, swiglu_out, mask=mask)

            # 计算最大绝对值
            abs_x = tl.abs(swiglu_out)
            max_vals = tl.maximum(max_vals, tl.max(abs_x, axis=1))

        # 计算 scale
        # INT8 输出：scale = max_vals / 127.0
        # FP8 输出：scale = max_vals / max_val（使用传入的 max_val 参数）
        scale = max_vals / max_val
        scale = tl.where(scale < 1e-10, 1.0, scale)

        # 存储 scale
        tl.store(scale_ptr + rows, scale, mask=row_mask)

        # =========================================================================
        # 第二阶段：使用 scale 进行量化
        # =========================================================================
        for col_start in range(0, half_cols, BLOCK_N):
            cols = col_start + tl.arange(0, BLOCK_N)
            col_mask = cols < half_cols
            mask = row_mask[:, None] & col_mask[None, :]

            swiglu_offsets = rows[:, None] * half_cols + cols[None, :]
            x = tl.load(swiglu_tmp_ptr + swiglu_offsets, mask=mask, other=0.0)

            x_quant = x / scale[:, None]

            if is_fp8_output:
                # FP8 输出：直接 clamp 后 cast，不需要 rint
                x_quant = tl.clamp(x_quant, -max_val, max_val)
                # 根据 fp8_type 选择正确的 FP8 类型
                # fp8_type: 0=E4M3FN (float8e4nv), 1=E5M2 (float8e5)
                if fp8_type == 0:
                    output = x_quant.to(tl.float8e4nv)
                else:
                    output = x_quant.to(tl.float8e5)
            else:
                # INT8 输出：银行家舍入（round half to even），匹配 NPU 的 CAST_RINT
                if round_mode == 0:
                    x_quant = rint_kernel(x_quant)
                else:
                    x_quant = tl.floor(x_quant)
                x_quant = tl.minimum(tl.maximum(x_quant, -128.0), 127.0)
                output = x_quant.to(tl.int8)

            tl.store(output_ptr + swiglu_offsets, output, mask=mask)


# ============================================================================
# 整行处理动态量化 kernel（half_cols <= 1024 专用）
# ============================================================================
# 多行整行处理：HALF_COLS 作为 constexpr 参数，一次性处理整行数据；
# BLOCK_M 控制同时处理的行数（多行批处理）。
# 整行 UB 暂存：dequant→swiglu→scale→quant 全部在 UB 中完成。
# 无中间缓冲区（swiglu_tmp），无中途 GM 存储。


@triton.jit
def dequant_swiglu_quant_dynamic_wholerow_kernel(
    x_ptr,
    output_ptr,
    scale_ptr,
    weight_scale_ptr,
    activation_scale_ptr,
    bias_ptr,
    quant_scale_ptr,
    n_rows,
    n_cols,
    has_weight_scale,
    has_activation_scale,
    has_bias,
    has_quant_scale,
    weight_scale_per_row: tl.constexpr,
    quant_scale_per_row: tl.constexpr,
    is_int32_input: tl.constexpr,
    activate_left: tl.constexpr,
    swiglu_mode: tl.constexpr,
    clamp_limit,
    glu_alpha,
    glu_bias,
    is_fp8_output: tl.constexpr,
    fp8_type: tl.constexpr,
    max_val,
    round_mode: tl.constexpr,
    rows_per_core: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HALF_COLS: tl.constexpr,
):
    """
    动态量化的 dequant + swiglu + quant kernel（多行整行 UB 暂存版本）。

    数据流：x[GM] → dequant → swiglu → swiglu_out[UB] → max_abs → scale → quant → output[GM]
    BLOCK_M 控制同时处理的行数，HALF_COLS 控制列范围。

    参数:
        BLOCK_M: 同时处理的行数
        HALF_COLS: 输出列数（n_cols // 2），作为编译时常量传入
    """
    pid = tl.program_id(0)  # 1D grid

    program_start_row = pid * rows_per_core
    program_end_row = tl.minimum(program_start_row + rows_per_core, n_rows)

    # 列索引（一次性处理整行，无需列循环）
    cols = tl.arange(0, HALF_COLS)
    col_mask = cols < HALF_COLS

    # =========================================================================
    # 外层循环：按 BLOCK_M 处理多行
    # =========================================================================
    for block_m_offset in range(0, rows_per_core, BLOCK_M):
        rows = program_start_row + block_m_offset + tl.arange(0, BLOCK_M)
        row_mask = (rows < program_end_row) & (rows < n_rows)
        mask = row_mask[:, None] & col_mask[None, :]

        # 预加载 activation_scale
        if has_activation_scale:
            activation_scale = tl.load(
                activation_scale_ptr + rows[:, None], mask=row_mask[:, None], other=1.0
            )
        else:
            activation_scale = tl.full([BLOCK_M, 1], 1.0, dtype=tl.float32)

        # =================================================================
        # 步骤 1: 加载并反量化 A = x[:, :HALF_COLS]
        # =================================================================
        if swiglu_mode == 0:  # 标准 SwiGLU
            a_offsets = rows[:, None] * n_cols + cols[None, :]
            if is_int32_input:
                a_raw = tl.load(x_ptr + a_offsets, mask=mask, other=0)
                a = a_raw.to(tl.float32)
            else:
                a = tl.load(x_ptr + a_offsets, mask=mask, other=0.0).to(tl.float32)

            if has_bias:
                if is_int32_input:
                    bias_a_raw = tl.load(
                        bias_ptr + cols[None, :], mask=col_mask[None, :], other=0
                    )
                    a = a + bias_a_raw.to(tl.float32)
                else:
                    bias_a = tl.load(
                        bias_ptr + cols[None, :], mask=col_mask[None, :], other=0.0
                    )
                    a = a + bias_a

            if has_weight_scale:
                if weight_scale_per_row:
                    ws_offsets_a = rows[:, None] * n_cols + cols[None, :]
                    weight_scale_a = tl.load(
                        weight_scale_ptr + ws_offsets_a, mask=mask, other=1.0
                    )
                else:
                    weight_scale_a = tl.load(
                        weight_scale_ptr + cols[None, :],
                        mask=col_mask[None, :],
                        other=1.0,
                    )
                a = a * weight_scale_a

            if has_activation_scale:
                a = a * activation_scale

            # =================================================================
            # 步骤 2: 加载并反量化 B = x[:, HALF_COLS:]
            # =================================================================
            b_offsets = rows[:, None] * n_cols + (cols[None, :] + HALF_COLS)
            b_mask = row_mask[:, None] & ((cols[None, :] + HALF_COLS) < n_cols)
            if is_int32_input:
                b_raw = tl.load(x_ptr + b_offsets, mask=b_mask, other=0)
                b = b_raw.to(tl.float32)
            else:
                b = tl.load(x_ptr + b_offsets, mask=b_mask, other=0.0).to(tl.float32)

            if has_bias:
                if is_int32_input:
                    bias_b_raw = tl.load(
                        bias_ptr + (cols[None, :] + HALF_COLS),
                        mask=col_mask[None, :],
                        other=0,
                    )
                    b = b + bias_b_raw.to(tl.float32)
                else:
                    bias_b = tl.load(
                        bias_ptr + (cols[None, :] + HALF_COLS),
                        mask=col_mask[None, :],
                        other=0.0,
                    )
                    b = b + bias_b

            if has_weight_scale:
                if weight_scale_per_row:
                    ws_offsets_b = rows[:, None] * n_cols + (cols[None, :] + HALF_COLS)
                    weight_scale_b = tl.load(
                        weight_scale_ptr + ws_offsets_b, mask=b_mask, other=1.0
                    )
                else:
                    weight_scale_b = tl.load(
                        weight_scale_ptr + (cols[None, :] + HALF_COLS),
                        mask=col_mask[None, :],
                        other=1.0,
                    )
                b = b * weight_scale_b

            if has_activation_scale:
                b = b * activation_scale

            # =================================================================
            # 步骤 3: SwiGLU 计算
            # =================================================================
            if activate_left:
                swiglu_out = swish_kernel(a) * b
            else:
                swiglu_out = a * swish_kernel(b)

        else:  # 变种 SwiGLU（奇偶交错）
            even_offsets = rows[:, None] * n_cols + (2 * cols[None, :])
            if is_int32_input:
                x_even_raw = tl.load(x_ptr + even_offsets, mask=mask, other=0)
                x_even = x_even_raw.to(tl.float32)
            else:
                x_even = tl.load(x_ptr + even_offsets, mask=mask, other=0.0).to(
                    tl.float32
                )

            if has_bias:
                if is_int32_input:
                    bias_even_raw = tl.load(
                        bias_ptr + (2 * cols[None, :]), mask=col_mask[None, :], other=0
                    )
                    x_even = x_even + bias_even_raw.to(tl.float32)
                else:
                    bias_even = tl.load(
                        bias_ptr + (2 * cols[None, :]),
                        mask=col_mask[None, :],
                        other=0.0,
                    )
                    x_even = x_even + bias_even

            if has_weight_scale:
                if weight_scale_per_row:
                    ws_offsets_even = rows[:, None] * n_cols + (2 * cols[None, :])
                    weight_scale_even = tl.load(
                        weight_scale_ptr + ws_offsets_even, mask=mask, other=1.0
                    )
                else:
                    weight_scale_even = tl.load(
                        weight_scale_ptr + (2 * cols[None, :]),
                        mask=col_mask[None, :],
                        other=1.0,
                    )
                x_even = x_even * weight_scale_even

            if has_activation_scale:
                x_even = x_even * activation_scale

            odd_offsets = rows[:, None] * n_cols + (2 * cols[None, :] + 1)
            if is_int32_input:
                x_odd_raw = tl.load(x_ptr + odd_offsets, mask=mask, other=0)
                x_odd = x_odd_raw.to(tl.float32)
            else:
                x_odd = tl.load(x_ptr + odd_offsets, mask=mask, other=0.0).to(
                    tl.float32
                )

            if has_bias:
                if is_int32_input:
                    bias_odd_raw = tl.load(
                        bias_ptr + (2 * cols[None, :] + 1),
                        mask=col_mask[None, :],
                        other=0,
                    )
                    x_odd = x_odd + bias_odd_raw.to(tl.float32)
                else:
                    bias_odd = tl.load(
                        bias_ptr + (2 * cols[None, :] + 1),
                        mask=col_mask[None, :],
                        other=0.0,
                    )
                    x_odd = x_odd + bias_odd

            if has_weight_scale:
                if weight_scale_per_row:
                    ws_offsets_odd = rows[:, None] * n_cols + (2 * cols[None, :] + 1)
                    weight_scale_odd = tl.load(
                        weight_scale_ptr + ws_offsets_odd, mask=mask, other=1.0
                    )
                else:
                    weight_scale_odd = tl.load(
                        weight_scale_ptr + (2 * cols[None, :] + 1),
                        mask=col_mask[None, :],
                        other=1.0,
                    )
                x_odd = x_odd * weight_scale_odd

            if has_activation_scale:
                x_odd = x_odd * activation_scale

            x_glu = tl.minimum(x_even, clamp_limit)
            x_linear = tl.clamp(x_odd, -clamp_limit, clamp_limit)
            swiglu_out = (
                x_glu * sigmoid_kernel(glu_alpha * x_glu) * (x_linear + glu_bias)
            )

        # =================================================================
        # 步骤 4: 应用 quant_scale
        # =================================================================
        if has_quant_scale:
            if quant_scale_per_row:
                qs_offsets = rows[:, None] * HALF_COLS + cols[None, :]
                quant_scale = tl.load(
                    quant_scale_ptr + qs_offsets, mask=mask, other=1.0
                )
            else:
                quant_scale = tl.load(
                    quant_scale_ptr + cols[None, :], mask=col_mask[None, :], other=1.0
                )
            swiglu_out = swiglu_out * quant_scale

        # =================================================================
        # 步骤 5: 计算动态 scale（每行最大绝对值）
        # =================================================================
        abs_x = tl.abs(swiglu_out)
        max_vals = tl.max(abs_x, axis=1)

        scale = max_vals / max_val
        scale = tl.where(scale < 1e-10, 1.0, scale)
        tl.store(scale_ptr + rows, scale, mask=row_mask)

        # =================================================================
        # 步骤 6: 量化（UB 中操作）
        # =================================================================
        x_quant = swiglu_out / scale[:, None]

        if is_fp8_output:
            x_quant = tl.clamp(x_quant, -max_val, max_val)
            if fp8_type == 0:
                output = x_quant.to(tl.float8e4nv)
            else:
                output = x_quant.to(tl.float8e5)
        else:
            if round_mode == 0:
                x_quant = rint_kernel(x_quant)
            else:
                x_quant = tl.floor(x_quant)
            x_quant = tl.minimum(tl.maximum(x_quant, -128.0), 127.0)
            output = x_quant.to(tl.int8)

        # =================================================================
        # 步骤 7: 写入输出
        # =================================================================
        output_offsets = rows[:, None] * HALF_COLS + cols[None, :]
        tl.store(output_ptr + output_offsets, output, mask=mask)
