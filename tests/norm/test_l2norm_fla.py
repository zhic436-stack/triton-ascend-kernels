# Copyright © 2026 Huawei Technologies Co., Ltd.
# Copyright contributors to the flash-linear-attention-npu project
import pytest
import torch
import torch.nn.functional as F

from triton_ascend_kernels.norm import l2norm_fwd_fla


def l2norm_fwd_torch(
    x: torch.Tensor, eps: float = 1e-6, output_dtype: torch.dtype = None
):
    x_shape_og = x.shape
    x_flat = x.view(-1, x.shape[-1])

    y = F.normalize(x_flat, p=2, dim=-1, eps=eps)
    if output_dtype is not None:
        y = y.to(output_dtype)

    rstd = 1.0 / torch.sqrt(
        torch.sum(x_flat.to(torch.float32) ** 2, dim=-1, keepdim=True) + eps
    )
    rstd = rstd.squeeze(-1)

    y = y.view(x_shape_og)
    rstd = rstd.view(x_shape_og[:-1])

    return y, rstd


@pytest.mark.parametrize("B", [1, 4])
@pytest.mark.parametrize("H", [2, 4])
@pytest.mark.parametrize("D", [32, 128])
@pytest.mark.parametrize("dtype", [torch.float32])
def test_accuracy_l2norm_fwd_fla(B: int, H: int, D: int, dtype: torch.dtype):
    torch.manual_seed(42)
    device = torch.device("npu")
    x = torch.randn(B, H, D, dtype=dtype).to(device)
    x = x * 0.5 + 0.3

    y_ref, rstd_ref = l2norm_fwd_torch(x, eps=1e-6)
    y_tri, rstd_tri = l2norm_fwd_fla(x, eps=1e-6)

    torch.testing.assert_close(y_ref, y_tri)
    torch.testing.assert_close(rstd_ref, rstd_tri)
