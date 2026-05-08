import sys
from pathlib import Path
import torch
import triton
import triton.language as tl

sys.path.append(str(Path(__file__).parents[2]))
from utils.utils import get_device


@triton.jit
def _rms_norm_fwd_fused(
    X,
    Y,
    W,
    Rstd,
    stride,
    N,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    Y += row * stride
    X += row * stride
    sq_mean = 0
    _mean = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for off in range(0, N, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        a = tl.load(X + cols, mask=cols < N, other=0.0).to(tl.float32)
        _mean += a * a
    sq_mean = tl.sum(_mean, axis=0) / N
    rstd = tl.rsqrt(sq_mean + eps)
    tl.store(Rstd + row, rstd)

    for off in range(0, N, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        w = tl.load(W + cols, mask=mask).to(tl.float32)
        x = tl.load(X + cols, mask=mask, other=0.0).to(tl.float32)
        x_hot = x * rstd
        y = x_hot * w
        tl.store(Y + cols, y, mask=mask)


def rms_norm(x, weight, eps=1e-5):
    """
    支持任意维度的 RMSNorm，最后一维为特征维度。
    """
    original_shape = x.shape
    # 展平为 2D: [*, N] -> [M, N]
    x_2d = x.reshape(-1, x.shape[-1])
    M, N = x_2d.shape
    y_2d = torch.empty((M, N), dtype=torch.float32, device=x.device)
    rstd = torch.empty((M,), dtype=torch.float32, device=x.device)

    MAX_FUSED_SIZE = 65536 // x.element_size()
    BLOCK_SIZE = min(MAX_FUSED_SIZE, triton.next_power_of_2(N))
    if N > BLOCK_SIZE:
        raise RuntimeError(
            f"Feature dim {N} too large for fused kernel (max {BLOCK_SIZE})."
        )
    num_warps = min(max(BLOCK_SIZE // 256, 1), 8)

    _rms_norm_fwd_fused[(M,)](
        x_2d,
        y_2d,
        weight,
        rstd,
        x_2d.stride(0),
        N,
        eps,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps,
        num_ctas=1,
    )

    y = y_2d.reshape(original_shape)
    return y, rstd


if __name__ == "__main__":

    device = get_device()
    x = torch.tensor([[[1, 2, 3], [4, 3, 2]], [[2, 3, 4], [5, 4, 3]]]).to(device)
    w = torch.ones(3).to(device)

    out_torch = rms_norm(x, w)
    print(out_torch)
