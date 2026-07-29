"""
dequant_swiglu_quant 静态量化基础实现。
数据在寄存器中流转，无中间缓冲区，支持 INT32 和 BF16 输入。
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
# 静态量化 kernel（支持自动寻优 BLOCK_M / BLOCK_N）
# ============================================================================


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 2, "BLOCK_N": 4096}),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 512}),
    ],
    key=["n_rows", "n_cols"],
)
@triton.jit
def dequant_swiglu_quant_static_kernel(
    x_ptr,
    output_ptr,
    scale_ptr,
    weight_scale_ptr,
    activation_scale_ptr,
    bias_ptr,
    quant_scale_ptr,
    quant_offset_ptr,
    n_rows,
    n_cols,
    has_weight_scale,
    has_activation_scale,
    has_bias,
    has_quant_scale,
    has_quant_offset,
    weight_scale_per_row: tl.constexpr,
    quant_scale_per_row: tl.constexpr,
    quant_scale_is_one: tl.constexpr,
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
    融合的 dequant + swiglu + quant 静态量化 kernel。
    数据在寄存器中流转，无中间 load/store。

    参数:
        weight_scale_per_row: 如果为 True，weight_scale 形状为 [n_rows, n_cols]；
                              否则形状为 [n_cols]
        quant_scale_per_row: 如果为 True，quant_scale 形状为 [n_rows, half_cols]；
                             否则形状为 [half_cols]
        quant_scale_is_one: 如果为 True，quant_scale 最后一维长度为 1（标量模式）；
                           否则为向量模式。NPU 标准实现中：
                           - 标量模式：y = x * quant_scale + quant_offset
                           - 向量模式：y = x / quant_scale + quant_offset
        activate_left: 如果为 True，对左半部分应用 swish；否则对右半部分应用 swish
        swiglu_mode: 0 表示标准 SwiGLU，1 表示变种 SwiGLU（奇偶交错）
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

        # 预加载 activation_scale
        if has_activation_scale:
            activation_scale = tl.load(
                activation_scale_ptr + rows[:, None], mask=row_mask[:, None], other=1.0
            )
        else:
            activation_scale = tl.full([BLOCK_M, 1], 1.0, dtype=tl.float32)

        # =========================================================================
        # 内层循环：逐块处理列（dequant → swiglu → quant）
        # =========================================================================
        for col_start in range(0, half_cols, BLOCK_N):
            cols = col_start + tl.arange(0, BLOCK_N)
            col_mask = cols < half_cols
            mask = row_mask[:, None] & col_mask[None, :]

            # -------------------------------------------------------------------------
            # 步骤 1: 加载并反量化
            # -------------------------------------------------------------------------
            if swiglu_mode == 0:  # 标准 SwiGLU
                # 加载左半部分 A = x[:, :H/2]
                a_offsets = rows[:, None] * n_cols + cols[None, :]
                if is_int32_input:
                    # INT32: 加载并转 float32
                    a_raw = tl.load(x_ptr + a_offsets, mask=mask, other=0)
                    a = a_raw.to(tl.float32)
                else:  # BF16
                    # BF16: 加载并转 float32
                    a = tl.load(x_ptr + a_offsets, mask=mask, other=0.0).to(tl.float32)

                # 加载 bias 并加到 a 上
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

                # 加载右半部分 B = x[:, H/2:]
                b_offsets = rows[:, None] * n_cols + (cols[None, :] + half_cols)
                b_mask = row_mask[:, None] & (cols[None, :] + half_cols < n_cols)
                if is_int32_input:
                    # INT32: 加载并转 float32
                    b_raw = tl.load(x_ptr + b_offsets, mask=b_mask, other=0)
                    b = b_raw.to(tl.float32)
                else:  # BF16
                    # BF16: 加载并转 float32
                    b = tl.load(x_ptr + b_offsets, mask=b_mask, other=0.0).to(
                        tl.float32
                    )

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

                # 应用 weight_scale、activation_scale 到 A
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

                # 应用 weight_scale、activation_scale 到 B
                if has_weight_scale:
                    if weight_scale_per_row:
                        ws_offsets_b = rows[:, None] * n_cols + (
                            cols[None, :] + half_cols
                        )
                        weight_scale_b = tl.load(
                            weight_scale_ptr + ws_offsets_b, mask=b_mask, other=1.0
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

            else:  # 变种 SwiGLU（奇偶交错）
                # 加载偶数列
                even_offsets = rows[:, None] * n_cols + (2 * cols[None, :])
                even_mask = row_mask[:, None] & (2 * cols[None, :] < n_cols)
                if is_int32_input:
                    # INT32: 加载并转 float32
                    x_even_raw = tl.load(x_ptr + even_offsets, mask=even_mask, other=0)
                    x_even = x_even_raw.to(tl.float32)
                else:
                    # BF16: 加载并转 float32
                    x_even = tl.load(
                        x_ptr + even_offsets, mask=even_mask, other=0.0
                    ).to(tl.float32)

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

                # 加载奇数列
                odd_offsets = rows[:, None] * n_cols + (2 * cols[None, :] + 1)
                odd_mask = row_mask[:, None] & (2 * cols[None, :] + 1 < n_cols)
                if is_int32_input:
                    # INT32: 加载并转 float32
                    x_odd_raw = tl.load(x_ptr + odd_offsets, mask=odd_mask, other=0)
                    x_odd = x_odd_raw.to(tl.float32)
                else:
                    # BF16: 加载并转 float32
                    x_odd = tl.load(x_ptr + odd_offsets, mask=odd_mask, other=0.0).to(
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

                # 应用 weight_scale、activation_scale 到偶数列
                if has_weight_scale:
                    if weight_scale_per_row:
                        ws_offsets_even = rows[:, None] * n_cols + (2 * cols[None, :])
                        weight_scale_even = tl.load(
                            weight_scale_ptr + ws_offsets_even,
                            mask=even_mask,
                            other=1.0,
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

                # 应用 weight_scale、activation_scale 到奇数列
                if has_weight_scale:
                    if weight_scale_per_row:
                        ws_offsets_odd = rows[:, None] * n_cols + (
                            2 * cols[None, :] + 1
                        )
                        weight_scale_odd = tl.load(
                            weight_scale_ptr + ws_offsets_odd, mask=odd_mask, other=1.0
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

            # -------------------------------------------------------------------------
            # 步骤 2: SwiGLU 计算（在寄存器中）
            # -------------------------------------------------------------------------
            if swiglu_mode == 0:  # 标准 SwiGLU
                if activate_left:
                    swiglu_out = swish_kernel(a) * b
                else:
                    swiglu_out = a * swish_kernel(b)
            else:  # 变种 SwiGLU
                x_glu = tl.minimum(x_even, clamp_limit)
                x_linear = tl.clamp(x_odd, -clamp_limit, clamp_limit)
                swish_out = x_glu * sigmoid_kernel(glu_alpha * x_glu)
                swiglu_out = swish_out * (x_linear + glu_bias)

            # -------------------------------------------------------------------------
            # 步骤 3: 静态量化（在寄存器中）
            # -------------------------------------------------------------------------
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

                # NPU 标准实现：
                # - quant_scale_is_one=True (标量模式): y = x * quant_scale
                # - quant_scale_is_one=False (向量模式): y = x / quant_scale
                if quant_scale_is_one:
                    swiglu_out = swiglu_out * quant_scale
                else:
                    swiglu_out = swiglu_out / quant_scale

            if has_quant_offset:
                quant_offset = tl.load(
                    quant_offset_ptr + cols[None, :], mask=col_mask[None, :], other=0.0
                )
                swiglu_out = swiglu_out + quant_offset

            # 根据 is_fp8_output 选择输出路径
            if is_fp8_output:
                # FP8 输出：clamp 后直接 cast
                swiglu_out = tl.minimum(tl.maximum(swiglu_out, -max_val), max_val)
                if round_mode == 0:
                    # rint 模式：银行家舍入
                    swiglu_out = rint_kernel(swiglu_out)
                else:
                    # floor 模式：向下取整
                    swiglu_out = tl.floor(swiglu_out)
                # 根据 fp8_type 选择正确的 FP8 类型
                # fp8_type: 0=E4M3FN (float8e4nv), 1=E5M2 (float8e5)
                if fp8_type == 0:
                    output = tl.cast(swiglu_out, tl.float8e4nv)
                else:
                    output = tl.cast(swiglu_out, tl.float8e5)
            else:
                # INT8 输出：根据 round_mode 选择舍入方式 + clamp + cast
                if round_mode == 0:
                    # rint 模式：银行家舍入
                    swiglu_out = rint_kernel(swiglu_out)
                else:
                    # floor 模式：向下取整
                    swiglu_out = tl.floor(swiglu_out)
                swiglu_out = tl.minimum(tl.maximum(swiglu_out, -128.0), 127.0)
                output = swiglu_out.to(tl.int8)

            # 存储 quantized 输出
            output_offsets = rows[:, None] * half_cols + cols[None, :]
            tl.store(output_ptr + output_offsets, output, mask=mask)

        # =========================================================================
        # 静态量化 scale 输出
        # =========================================================================
        # NPU 静态量化 kernel 不输出 scale，这里输出 1.0 作为默认值
        tl.store(scale_ptr + rows, 1.0, mask=row_mask)


# ============================================================================
# 整行处理静态量化 kernel（half_cols <= 1024 专用）
# ============================================================================
# 多行整行处理：HALF_COLS 作为 constexpr 参数，一次性处理整行数据；
# BLOCK_M 控制同时处理的行数（多行批处理）。
# 整行 UB 暂存：dequant→swiglu→quant 全部在 UB 中完成。
# 无中间缓冲区，无中途 GM 存储。


@triton.jit
def dequant_swiglu_quant_static_wholerow_kernel(
    x_ptr,
    output_ptr,
    scale_ptr,
    weight_scale_ptr,
    activation_scale_ptr,
    bias_ptr,
    quant_scale_ptr,
    quant_offset_ptr,
    n_rows,
    n_cols,
    has_weight_scale,
    has_activation_scale,
    has_bias,
    has_quant_scale,
    has_quant_offset,
    weight_scale_per_row: tl.constexpr,
    quant_scale_per_row: tl.constexpr,
    quant_scale_is_one: tl.constexpr,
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
    融合的 dequant + swiglu + quant 静态量化 kernel（多行整行 UB 暂存版本）。

    数据流：x[GM] → dequant → swiglu → quant_scale/offset → quant → output[GM]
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
        # 步骤 4: 静态量化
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

            if quant_scale_is_one:
                swiglu_out = swiglu_out * quant_scale
            else:
                swiglu_out = swiglu_out / quant_scale

        if has_quant_offset:
            quant_offset = tl.load(
                quant_offset_ptr + cols[None, :], mask=col_mask[None, :], other=0.0
            )
            swiglu_out = swiglu_out + quant_offset

        if is_fp8_output:
            swiglu_out = tl.minimum(tl.maximum(swiglu_out, -max_val), max_val)
            if round_mode == 0:
                swiglu_out = rint_kernel(swiglu_out)
            else:
                swiglu_out = tl.floor(swiglu_out)
            if fp8_type == 0:
                output = tl.cast(swiglu_out, tl.float8e4nv)
            else:
                output = tl.cast(swiglu_out, tl.float8e5)
        else:
            if round_mode == 0:
                swiglu_out = rint_kernel(swiglu_out)
            else:
                swiglu_out = tl.floor(swiglu_out)
            swiglu_out = tl.minimum(tl.maximum(swiglu_out, -128.0), 127.0)
            output = swiglu_out.to(tl.int8)

        # =================================================================
        # 步骤 5: 写入输出
        # =================================================================
        output_offsets = rows[:, None] * HALF_COLS + cols[None, :]
        tl.store(output_ptr + output_offsets, output, mask=mask)

        tl.store(scale_ptr + rows, 1.0, mask=row_mask)
