"""
AvgPool3D Triton 实现 - GPU / NPU 共用版.

设计:
  - 任务粒度: 一个 program 处理若干 "输出行" (n, c, od, oh), 一行内一次性
    向量化算完所有 OW 个元素.
  - host 端用 ``BLOCK_OW = next_pow2(OW)`` 直接确定向量宽度, 不再 autotune.
  - host 端固定 grid = (NUM_AI_CORE,), 总行数精确均分.
  - GPU / NPU 共用同一份 kernel 与 launch 逻辑, 仅 device 分发由 PyTorch
    自动完成. 这套 NPU 友好的 "kernel 内串行行循环 + 单行向量化" 范式在 GPU 上
    会比传统 2D tile 慢, 但换来代码统一.
"""
import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

try:
    import torch_npu
except ImportError:
    pass


NUM_AI_CORE = int(os.environ.get("AVGPOOL3D_NUM_AI_CORE", 40))


@triton.jit
def avg_pool3d_kernel(
    output_ptr,
    input_ptr,
    N,
    C,
    D,
    H,
    W,
    SD,
    SH,
    SW,
    OD,
    OH,
    OW,
    in_stride_n,
    in_stride_c,
    in_stride_d,
    in_stride_h,
    in_stride_w,
    out_stride_n,
    out_stride_c,
    out_stride_d,
    out_stride_h,
    out_stride_w,
    rows_per_core,
    total_rows,
    KD: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    BLOCK_OW: tl.constexpr,
):
    """
    切分思路:
      - 一行 = 一个 (n, c, od, oh), 内部包含 OW 个连续输出元素
      - 总行数 = N * C * OD * OH; host 端均分成 NUM_AI_CORE 份
      - 每个 program 串行处理 rows_per_core 行
      - 每行一次性向量化算完: tl.arange(0, BLOCK_OW) + ow_mask
    """
    pid = tl.program_id(0)

    ow_vec = tl.arange(0, BLOCK_OW)  # [BLOCK_OW]
    ow_mask = ow_vec < OW  # [BLOCK_OW]
    pool_size = KD * KH * KW

    for i in range(rows_per_core):
        row_idx = pid * rows_per_core + i
        row_mask = row_idx < total_rows

        # 把线性 row_idx 还原成 4 维输出坐标 (n, c, od, oh).
        # 线性化顺序: 最外层是 n, 然后 c, 再 od, 最内层是 oh.
        # 反推时按从内到外取模 + 整除即可拿回每一维.
        oh = row_idx % OH
        od = (row_idx // OH) % OD
        c = (row_idx // (OH * OD)) % C
        n = row_idx // (OH * OD * C)

        # in_base: 当前输出行所在样本 (n, c) 在 input 中的字节偏移基地址.
        # 提到内层循环外只算一次, 内层只在它上面叠加 (d, h, w) 偏移.
        # int64 防止超大 shape 下 N*C*D*H*W 溢出 int32.
        in_base = n * in_stride_n.to(tl.int64) + c * in_stride_c.to(tl.int64)

        w_offsets = ow_vec * SW  # [BLOCK_OW] 本行所有输出元素对应的 w_in 起点
        acc = tl.zeros([BLOCK_OW], dtype=tl.float32)

        # KD/KH/KW 是 constexpr, 编译器会 unroll 三层
        for kd in tl.static_range(KD):
            for kh in tl.static_range(KH):
                for kw in tl.static_range(KW):
                    addr = (
                        in_base
                        + (od * SD + kd) * in_stride_d
                        + (oh * SH + kh) * in_stride_h
                        + (w_offsets + kw) * in_stride_w
                    )
                    acc += tl.load(input_ptr + addr, mask=ow_mask & row_mask, other=0.0)

        avg = acc / pool_size

        out_addr = (
            n * out_stride_n
            + c * out_stride_c
            + od * out_stride_d
            + oh * out_stride_h
            + ow_vec * out_stride_w
        )
        tl.store(output_ptr + out_addr, avg, mask=ow_mask & row_mask)


def _triple(x):
    if isinstance(x, int):
        return (x, x, x)
    return tuple(x)


def avg_pool3d_triton(input_tensor, kernel_size, stride=None, padding=0):
    """
    GPU / NPU 共用入口. 通过 input_tensor.device.type 自动分发到 cuda 或 npu.
    """
    KD, KH, KW = _triple(kernel_size)
    SD, SH, SW = _triple(stride if stride is not None else (KD, KH, KW))
    PD, PH, PW = _triple(padding)

    N, C, D, H, W = input_tensor.shape
    OD = (D + 2 * PD - KD) // SD + 1
    OH = (H + 2 * PH - KH) // SH + 1
    OW = (W + 2 * PW - KW) // SW + 1

    output = torch.empty(
        (N, C, OD, OH, OW),
        dtype=input_tensor.dtype,
        device=input_tensor.device,
    )

    if PD > 0 or PH > 0 or PW > 0:
        input_padded = F.pad(input_tensor, (PW, PW, PH, PH, PD, PD), value=0.0)
    else:
        input_padded = input_tensor.contiguous()

    in_s = input_padded.stride()
    out_s = output.stride()

    # host 均分到固定核数 (NPU AI Core 默认 40, GPU 沿用同一常量以保持代码统一)
    total_rows = N * C * OD * OH
    rows_per_core = (total_rows + NUM_AI_CORE - 1) // NUM_AI_CORE
    BLOCK_OW = triton.next_power_of_2(OW)

    grid = (NUM_AI_CORE,)

    avg_pool3d_kernel[grid](
        output,
        input_padded,
        N,
        C,
        D,
        H,
        W,
        SD,
        SH,
        SW,
        OD,
        OH,
        OW,
        in_s[0],
        in_s[1],
        in_s[2],
        in_s[3],
        in_s[4],
        out_s[0],
        out_s[1],
        out_s[2],
        out_s[3],
        out_s[4],
        rows_per_core,
        total_rows,
        KD=KD,
        KH=KH,
        KW=KW,
        BLOCK_OW=BLOCK_OW,
    )
    return output
