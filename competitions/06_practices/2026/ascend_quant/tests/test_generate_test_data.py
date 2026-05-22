import math
import random
from typing import List, Tuple, Optional, Union

import torch

# ---------- 全局配置 ----------
RANDOM_SEED = 42
MAX_ELEMENTS_PER_TENSOR = 500_000  # 避免 GPU 内存爆炸
MAX_DIM_SIZE = 128  # 随机形状的最大维度尺寸
MAX_NDIM = 5  # 最大维度数

# 支持的量化类型映射
DTYPE_MAP = {
    "INT8": (torch.qint8, -128, 127),
    "UINT8": (torch.quint8, 0, 255),
    "INT32": (torch.qint32, -2147483648, 2147483647),
}

test_case_count = 0


# ---------- 随机形状生成 ----------
def random_shape(
    max_ndim: int = MAX_NDIM,
    max_dim_size: int = MAX_DIM_SIZE,
    allow_zero: bool = False,
    max_elements: int = MAX_ELEMENTS_PER_TENSOR,
) -> Tuple[int, ...]:
    """生成随机形状，控制总元素数不超过 max_elements"""
    while True:
        ndim = random.randint(1, max_ndim)
        shape = []
        for _ in range(ndim):
            if allow_zero and random.random() < 0.1:
                dim = 0
            else:
                dim = random.randint(1, max_dim_size)
            shape.append(dim)
        total = 1
        for d in shape:
            total *= d
        if total <= max_elements:
            return tuple(shape)


# 常见形状（包括边界）
COMMON_SHAPES = [
    (1,),  # 标量
    (10,),  # 1D 小
    (512,),  # 1D 大
    (64, 64),  # 2D 方阵
    (3, 224, 224),  # 3D 图像风格
    (128, 128, 128),  # 3D 较大
    (4, 3, 32, 32),  # 4D 小 batch
    (8, 64, 64, 3),  # 4D 通道最后
    (2, 3, 4, 5, 6),  # 5D
    (0,),  # 空 1D
    (0, 10),  # 空 2D
    (0, 64, 64),  # 空 3D
    (1, 1, 1, 1),  # 全1形状
    (8, 2048, 4096),  # 大矩形
]


# ---------- 极值数据生成 ----------
def generate_extreme_tensor(shape: Tuple[int, ...], magnitude: str) -> torch.Tensor:
    """
    magnitude:
        - "tiny":   [-0.1, 0.1]
        - "small":  [-1, 1]
        - "medium": [-30, 30]   （原默认）
        - "large":  [-1e4, 1e4]
        - "huge":   [-1e6, 1e6]
        - "mixed":  90% 小值 + 10% 离群点（绝对值 1e4~1e5）
    """
    n = math.prod(shape)
    if magnitude == "tiny":
        x = torch.randn(n) * 0.05  # 约 [-0.15, 0.15]
    elif magnitude == "small":
        x = torch.randn(n) * 0.5  # 约 [-1.5, 1.5]
    elif magnitude == "medium":
        x = torch.randn(n) * 30  # 约 [-90, 90]
    elif magnitude == "large":
        x = torch.randn(n) * 1e4
        x = x.clamp(-1e5, 1e5)
    elif magnitude == "huge":
        x = torch.randn(n) * 1e5
        x = x.clamp(-1e6, 1e6)
    elif magnitude == "mixed":
        # 90% 小值 (N(0,0.5))，10% 离群点（均匀分布在 [-1e5,-1e4] U [1e4,1e5]）
        x = torch.randn(n) * 0.5
        outlier_mask = torch.rand(n) < 0.1
        n_outliers = outlier_mask.sum().item()
        if n_outliers > 0:
            # 离群点符号随机，绝对值在 1e4 到 1e5 之间
            outliers_abs = torch.empty(n_outliers).uniform_(1e4, 1e5)
            outliers_sign = torch.where(torch.rand(n_outliers) > 0.5, 1, -1)
            x[outlier_mask] = outliers_abs * outliers_sign
    else:
        raise ValueError(f"Unknown magnitude: {magnitude}")
    return x.reshape(shape)


# ---------- 动态量化参数计算（带饱和截断） ----------
def get_scale_zp_dynamic(
    x: torch.Tensor,
    qmin: int,
    qmax: int,
    saturation_quantile: Optional[float] = 0.999,
) -> Tuple[float, int]:
    """
    根据输入数据动态计算 scale 和 zero_point。
    若 saturation_quantile 不为 None，则使用百分位数截断，抑制离群点。
    """
    if x.numel() == 0:
        return 1.0, 0

    if saturation_quantile is not None:
        # 使用饱和截断：取低 saturation_quantile 和高 saturation_quantile 分位数
        p_low = torch.quantile(x.flatten().float(), 1 - saturation_quantile).item()
        p_high = torch.quantile(x.flatten().float(), saturation_quantile).item()
        # 保证范围不为零
        if p_high - p_low < 1e-7:
            p_low = p_low - 0.5
            p_high = p_high + 0.5
        min_val, max_val = p_low, p_high
    else:
        min_val, max_val = x.min().item(), x.max().item()
        if min_val == max_val:
            min_val = min_val - 0.5
            max_val = max_val + 0.5

    scale = (max_val - min_val) / (qmax - qmin)
    if scale < 1e-7:
        scale = 1e-7
        zero_point = 0
    else:
        zero_point = qmin - round(min_val / scale)
        zero_point = max(qmin, min(qmax, zero_point))
    return scale, zero_point


# ---------- 生成 per-tensor 测试用例 ----------
def generate_per_tensor_case(
    shape: Tuple[int, ...],
    dst_type: str,
    magnitude: str = "medium",
    scale: Optional[float] = None,
    zero_point: Optional[int] = None,
    use_saturation: bool = True,
):
    global test_case_count
    x = generate_extreme_tensor(shape, magnitude)

    q_dtype, qmin, qmax = DTYPE_MAP[dst_type]

    if scale is None or zero_point is None:
        # 使用动态参数，可选择是否饱和截断
        scale, zero_point = get_scale_zp_dynamic(
            x, qmin, qmax, saturation_quantile=0.999 if use_saturation else None
        )

    # PyTorch 量化作为 Ground Truth
    q_tensor = torch.quantize_per_tensor(x, scale, zero_point, q_dtype)
    gt = q_tensor.int_repr()

    print(
        f"test_number:{test_case_count}, shape:{shape}, magnitude:{magnitude}, dst_type:{dst_type}, scale:{scale}, zero_point:{zero_point}"
    )
    test_case_count += 1
    return {
        "type": "per_tensor",
        "shape": shape,
        "dst_type": dst_type,
        "magnitude": magnitude,
        "x": x,
        "scale": scale,
        "zero_point": zero_point,
        "gt": gt,
    }


# ---------- 生成 per-channel 测试用例 ----------
def generate_per_channel_case(
    shape: Tuple[int, ...],
    axis: int,
    dst_type: str,
    magnitude: str = "medium",
    scales: Optional[torch.Tensor] = None,
    zero_points: Optional[torch.Tensor] = None,
    use_saturation: bool = True,
):
    global test_case_count

    x = generate_extreme_tensor(shape, magnitude)
    axis_len = shape[axis]
    q_dtype, qmin, qmax = DTYPE_MAP[dst_type]

    if scales is None or zero_points is None:
        scales = torch.zeros((axis_len,), dtype=torch.float32)
        zero_points = torch.zeros((axis_len,), dtype=getattr(torch, dst_type.lower()))

        # 对每个通道独立计算 scale 和 zero_point
        permute_arr = [d for d in range(x.ndim) if d != axis]
        permute_arr.insert(0, axis)
        x_new = x.permute(tuple(permute_arr))

        for i in range(axis_len):
            x_ = x_new[i]

            scale, zero_point = get_scale_zp_dynamic(
                x_, qmin, qmax, saturation_quantile=0.999 if use_saturation else None
            )
            scales[i] = scale
            zero_points[i] = zero_point

    q_tensor = torch.quantize_per_channel(
        x, scales, zero_points.to(torch.int32), axis, q_dtype
    )
    gt = q_tensor.int_repr()

    print(
        f"test_number:{test_case_count}, shape:{shape}, magnitude:{magnitude}, dst_type:{dst_type}, scale:{scales}, zero_point:{zero_points}"
    )
    test_case_count += 1

    return {
        "type": "per_channel",
        "shape": shape,
        "axis": axis,
        "dst_type": dst_type,
        "magnitude": magnitude,
        "x": x,
        "scales": scales,
        "zero_points": zero_points,
        "gt": gt,
    }


def get_size(shape):
    size = 1
    for i in shape:
        size *= i
    return size


def swap_shape_idx(s, i, j):
    l1 = s[i]
    s[i] = s[j]
    s[j] = l1


# ---------- 主函数：生成所有测试用例 ----------
def main():
    random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    test_cases = []

    # 1. Per-tensor：常见形状 + 所有量级
    magnitudes = ["tiny", "small", "medium", "large", "huge", "mixed"]
    for shape in COMMON_SHAPES:
        for mag in magnitudes:
            # 空张量只测试几个量级，避免浪费
            if 0 in shape and mag in ["large", "huge", "mixed"]:
                continue
            for dst in ["INT8", "UINT8", "INT32"]:
                use_saturation = True if random.random() > 0.5 else None
                if get_size(shape) > 50000:
                    if not (mag == "medium" or mag == "small"):
                        continue
                    use_saturation = None
                test_cases.append(
                    generate_per_tensor_case(
                        shape, dst, magnitude=mag, use_saturation=use_saturation
                    )
                )

    # 2. Per-tensor：随机形状（非空） + 三种典型量级
    for _ in range(30):
        shape = random_shape(allow_zero=False)
        for mag in ["tiny", "medium", "large"]:
            for dst in ["INT8", "UINT8"]:
                use_saturation = True if random.random() > 0.5 else None
                if get_size(shape) > 50000:
                    use_saturation = None
                test_cases.append(
                    generate_per_tensor_case(
                        shape, dst, magnitude=mag, use_saturation=use_saturation
                    )
                )

    # 3. Per-channel：常见形状 + 几种量级
    channel_common = [
        ((64, 128), 0),  # 2D axis=0
        ((64, 128), 1),  # 2D axis=1
        ((32, 32, 32), 1),  # 3D axis=1
        ((8, 3, 64, 64), 3),  # 4D axis=3
        ((4, 5, 6, 7), 2),  # 4D axis=2
        ((8, 2048, 4096), 1),  # 3D axis=1
    ]
    for (shape, axis) in channel_common:
        for mag in ["tiny", "medium", "large"]:
            for dst in ["INT8", "UINT8"]:
                use_saturation = True if random.random() > 0.5 else None
                if get_size(shape) > 50000:
                    if mag != "medium":
                        continue
                    use_saturation = None
                test_cases.append(
                    generate_per_channel_case(
                        shape, axis, dst, magnitude=mag, use_saturation=use_saturation
                    )
                )

    # 4. Per-channel：随机形状 + 随机轴
    for _ in range(10):
        shape = random_shape(max_ndim=6, max_dim_size=128, allow_zero=False)
        axis = random.randint(0, len(shape) - 1)
        for mag in ["tiny", "medium"]:
            for dst in ["INT8", "UINT8", "INT32"]:
                use_saturation = True if random.random() > 0.5 else None
                if get_size(shape) > 50000 or dst == "INT32":
                    use_saturation = None
                test_cases.append(
                    generate_per_channel_case(
                        shape, axis, dst, magnitude=mag, use_saturation=use_saturation
                    )
                )

    # 保存文件
    save_path = "quant_test_data.pt"
    torch.save(test_cases, save_path)
    print(f"Generated {len(test_cases)} test cases, saved to {save_path}")


if __name__ == "__main__":
    main()
