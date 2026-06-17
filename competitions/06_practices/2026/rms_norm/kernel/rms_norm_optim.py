import sys
from pathlib import Path
import torch
import triton
import triton.language as tl

sys.path.append(str(Path(__file__).parents[2]))
from utils.utils import get_device


@triton.autotune(
    configs=[
        # 平衡型 / 通用形状
        triton.Config({"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 512}),  # 8192
        triton.Config({"BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 256}),  # 8192
        triton.Config({"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128}),  # 8192
        # 行大列小 (N 较小，可以多处理几行)
        triton.Config({"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 64}),  # 8192
        triton.Config({"BLOCK_SIZE_M": 256, "BLOCK_SIZE_N": 32}),  # 8192
        triton.Config({"BLOCK_SIZE_M": 512, "BLOCK_SIZE_N": 16}),  # 8192
        triton.Config({"BLOCK_SIZE_M": 1024, "BLOCK_SIZE_N": 8}),  # 8192
        # 列大行小 (M 较小，每行处理更多列)
        triton.Config({"BLOCK_SIZE_M": 8, "BLOCK_SIZE_N": 1024}),  # 8192
        triton.Config({"BLOCK_SIZE_M": 4, "BLOCK_SIZE_N": 2048}),  # 8192
        # 接近极限的非 2 的幂次组合 (乘积 < 14336)
        triton.Config({"BLOCK_SIZE_M": 24, "BLOCK_SIZE_N": 512}),  # 12288
        triton.Config({"BLOCK_SIZE_M": 48, "BLOCK_SIZE_N": 256}),  # 12288
        triton.Config({"BLOCK_SIZE_M": 96, "BLOCK_SIZE_N": 128}),  # 12288
        triton.Config({"BLOCK_SIZE_M": 12, "BLOCK_SIZE_N": 1024}),  # 12288
        triton.Config({"BLOCK_SIZE_M": 14, "BLOCK_SIZE_N": 1024}),  # 14336
        # 更极端的行大列小，但确保积不超标
        triton.Config({"BLOCK_SIZE_M": 2048, "BLOCK_SIZE_N": 4}),  # 8192
        triton.Config(
            {"BLOCK_SIZE_M": 4096, "BLOCK_SIZE_N": 2}
        ),  # 8192  注意：BLOCK_SIZE_N 过小可能影响向量化，但 autotune 会择优
    ],
    key=["M", "N"],  # 根据总行数 M 和列数 N 选择最佳配置
)
@triton.jit
def _rms_norm_fwd_fused(
    X,
    Y,
    W,
    stride_x,
    stride_y,
    n_rows,
    N,
    eps,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)  # pid 总数， grid的第一个维度数据

    num_row_groups = (n_rows + BLOCK_SIZE_M - 1) // BLOCK_SIZE_M

    for group_id in range(
        pid, num_row_groups, num_programs
    ):  # 每个pid循环处理一个block_size_m, 每个block均等分配给每个pid
        row_start = group_id * BLOCK_SIZE_M
        rows = row_start + tl.arange(0, BLOCK_SIZE_M)
        row_mask = rows < n_rows

        # --- 第一遍：计算每行的 sum(x^2) ---
        sq_acc = tl.zeros([BLOCK_SIZE_M], dtype=tl.float32)
        for off in range(0, N, BLOCK_SIZE_N):
            cols = off + tl.arange(0, BLOCK_SIZE_N)
            col_mask = cols < N
            x_ptrs = X + rows[:, None] * stride_x + cols[None, :]
            x = tl.load(
                x_ptrs,
                mask=row_mask[:, None] & col_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            sq_acc += tl.sum(x * x, axis=1)

        mean_square = sq_acc / N
        rstd = tl.rsqrt(mean_square + eps)
        rstd = tl.where(row_mask, rstd, 0.0)

        # --- 第二遍：归一化并写入输出 ---
        for off in range(0, N, BLOCK_SIZE_N):
            cols = off + tl.arange(0, BLOCK_SIZE_N)
            col_mask = cols < N

            x_ptrs = X + rows[:, None] * stride_x + cols[None, :]
            w_ptrs = W + cols
            y_ptrs = Y + rows[:, None] * stride_y + cols[None, :]

            x = tl.load(
                x_ptrs,
                mask=row_mask[:, None] & col_mask[None, :],
                other=0.0,
            ).to(tl.float32)

            w = tl.load(w_ptrs, mask=col_mask, other=0.0).to(tl.float32)

            y = x * rstd[:, None] * w[None, :]

            tl.store(
                y_ptrs,
                y.to(Y.dtype.element_ty),
                mask=row_mask[:, None] & col_mask[None, :],
            )


def rms_norm_optim(x, weight, eps=1e-5):
    original_shape = x.shape
    x_2d = x.reshape(-1, x.shape[-1])
    M, N = x_2d.shape
    y_2d = torch.empty((M, N), dtype=x.dtype, device=x.device)

    num_vector_cores = triton.runtime.driver.active.utils.get_device_properties("npu")[
        "num_vectorcore"
    ]
    grid = (num_vector_cores,)

    _rms_norm_fwd_fused[grid](
        x_2d,
        y_2d,
        weight,
        x_2d.stride(0),
        y_2d.stride(0),
        M,
        N,
        eps,
    )

    y = y_2d.reshape(original_shape)
    return y


if __name__ == "__main__":
    device = get_device()

    torch.manual_seed(42)
    x = torch.rand((8192, 4096), dtype=torch.float16, device=device)
    w = torch.rand(4096, dtype=torch.float16, device=device)

    torch.npu.synchronize()

    import time

    for _ in range(20):
        start = time.perf_counter()
        torch.npu.synchronize()
        _ = rms_norm_optim(x, w)
        torch.npu.synchronize()
        end = time.perf_counter()
        print(f"op time:{(end - start)*1000:.3f}ms")

    print("optimized kernel test completed")
