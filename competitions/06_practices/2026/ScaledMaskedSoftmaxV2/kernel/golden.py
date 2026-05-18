import torch
import torch_npu


def golden_npu(x, mask, scale):
    y_torch = torch_npu.npu_scaled_masked_softmax(x, mask, scale, False)
    return y_torch


def golden_cpu(x, mask, scale):
    dtype = x.dtype
    x = x.to(torch.float32)

    x_scaled = x * scale
    y_torch = torch.softmax(x_scaled, dim=-1)
    y_torch = torch.where(mask, y_torch, float(0))

    return y_torch.to(dtype)


def golden(x, mask, scale, device="npu"):
    if device == "npu":
        return golden_npu(x.to("npu"), mask.to("npu"), scale)
    else:
        return golden_cpu(x.to("cpu"), mask.to("cpu"), scale)
