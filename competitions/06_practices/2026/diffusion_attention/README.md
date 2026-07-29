# diffusion_attention

基于 Triton-Ascend 实现的 Flash Attention 前向算子，对标 `torch_npu.npu_fusion_attention`。

## 算子原型

```python
diffusion_attention_fwd(
    query,
    key,
    value,
    mask,
    scale=1.0,
    enable_gqa=False,
) -> (output, lse)
```

## 输入参数

| 参数 | 类型 | 形状 | 必选 | 说明 |
|------|------|------|------|------|
| query | Tensor | [B, N, S, H] | 是 | Query，float32 |
| key | Tensor | [B, N_kv, S, H] | 是 | Key，float32 |
| value | Tensor | [B, N_kv, S, H] | 是 | Value，float32 |
| mask | Tensor | [S, S] | 是 | Attention mask，bool，True=保留 |
| scale | float | - | 否 | QK^T 缩放因子，默认 1.0 |
| enable_gqa | bool | - | 否 | 启用 GQA，默认 False |

## 输出

| 输出 | 类型 | 形状 | 说明 |
|------|------|------|------|
| output | Tensor | [B, N, S, H] | float32，attention 输出 |
| lse | Tensor | [B, N, S] | float32，LogSumExp，用于反向传播 |

## 约束

- query/key/value 必须是 4D 张量，dtype 为 float32
- mask 必须是 2D 方阵 `[S, S]`，dtype 为 bool
- H 必须为 64 或 128
- GQA 时 `N % N_kv == 0`，非 GQA 时 `N == N_kv`

## 快速开始

```python
import torch
from src.diffusion_attention import diffusion_attention_fwd

# 基础前向
B, N, S, H = 1, 4, 64, 64
query = torch.randn(B, N, S, H, dtype=torch.float32, device="npu")
key = torch.randn(B, N, S, H, dtype=torch.float32, device="npu")
value = torch.randn(B, N, S, H, dtype=torch.float32, device="npu")
mask = torch.ones(S, S, dtype=torch.bool, device="npu")
scale = 1.0 / (H ** 0.5)

output, lse = diffusion_attention_fwd(
    query, key, value, mask, scale=scale
)

# GQA 模式
B, N, S, H = 1, 16, 256, 64
N_kv = 4
query = torch.randn(B, N, S, H, dtype=torch.float32, device="npu")
key = torch.randn(B, N_kv, S, H, dtype=torch.float32, device="npu")
value = torch.randn(B, N_kv, S, H, dtype=torch.float32, device="npu")
mask = torch.ones(S, S, dtype=torch.bool, device="npu")

output, lse = diffusion_attention_fwd(
    query, key, value, mask, scale=scale, enable_gqa=True
)
```

## 性能优化

算子使用 `@triton.autotune` 自动选择最优配置：

- **小 shape**：BLOCK_R=64, BLOCK_C=64
- **大 shape**：BLOCK_R=64, BLOCK_C=128 + multibuffer + tile_mix
