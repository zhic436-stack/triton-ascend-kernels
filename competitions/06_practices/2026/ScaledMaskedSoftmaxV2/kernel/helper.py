import torch


def calculate_errors(
    pred: torch.Tensor, target: torch.Tensor, epsilon: float = 1e-8
) -> tuple[float, float]:
    """
    同时计算两个 tensor 的平均绝对误差 (MAE) 和 平均相对误差 (MRE)

    Args:
        pred: 预测值 tensor
        target: 真实值 tensor
        epsilon: 极小值，用于防止相对误差分母为0

    Returns:
        tuple: (mae, mre)，分别为平均绝对误差和平均相对误差（Python原生float类型）
    """
    assert pred.shape == target.shape, "输入的两个Tensor shape形状必须一致"

    # 确保数据类型一致且为浮点型
    pred = pred.float()
    target = target.float()

    # 1. 计算平均绝对误差 (MAE)
    mae = torch.abs(pred - target).mean().item()

    # 2. 计算平均相对误差 (MRE)，加上 epsilon 避免除零错误
    relative_errors = torch.abs(pred - target) / (torch.abs(target) + epsilon)
    mre = relative_errors.mean().item()

    return mae, mre


def check_device():
    """
    自动检测设备类型，优先级：华为昇腾 NPU > NVIDIA GPU > CPU
    如果检测到可用设备则返回对应的 torch.device，否则默认返回 CPU。
    """
    # 1. 优先检测华为昇腾 NPU (Ascend)
    # 检查是否有 torch_npu 库且 NPU 是否可用
    if hasattr(torch, "npu") and torch.npu.is_available():
        return "npu"

    # 2. 其次检测 NVIDIA GPU (CUDA)
    elif torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        gpu_name = torch.cuda.get_device_name(0)
        return "cuda"

    # 3. 兜底方案：使用 CPU
    else:
        return "cpu"


def current_device_str():
    if check_device() == "gpu":
        return "cuda"
    return check_device()


# --- 简单测试一下 ---
if __name__ == "__main__":
    # 模拟一些预测值和真实值
    y_pred = torch.tensor([2.5, 0.0, 2.0, 8.0])
    y_true = torch.tensor([3.0, -0.5, 2.0, 7.0])

    # 一行代码直接获取两个误差指标
    mae_result, mre_result = calculate_errors(y_pred, y_true)

    print(f"平均绝对误差 (MAE): {mae_result:.4f}")
    print(f"平均相对误差 (MRE): {mre_result:.4f}")
