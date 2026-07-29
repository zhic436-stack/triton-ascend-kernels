# diffusion_attention 算子设计文档

## 1. 概述

### 1.1 算子功能

`diffusion_attention` 是一个前向 Flash Attention 算子，使用 Triton-Ascend DSL 在 Ascend NPU 上实现。该算子对标 `torch_npu.npu_fusion_attention` NPU 原生算子，支持 Grouped Query Attention (GQA) 和自定义 attention mask。

### 1.2 计算流程

```
输入 Q [B,N,S,H], K [B,N_kv,S,H], V [B,N_kv,S,H], mask [S,S]
    │
    ├─ 分块加载
    │   ├─ Q 按行分块 [BLOCK_R, H]
    │   ├─ K 按列分块 [BLOCK_C, H] → transpose
    │   └─ V 按列分块 [BLOCK_C, H]
    │
    ├─ Online Softmax Flash Attention（逐块累加）
    │   ├─ scores = Q_block @ K_block^T * scale
    │   ├─ scores = mask(scores, mask_block)
    │   ├─ 更新 running max: m_new = max(m, max(scores))
    │   ├─ 更新 running exp_sum: l_new = exp(m-m_new)*l + sum(exp(scores-m_new))
    │   └─ 更新 output: o = exp(m-m_new)*o + softmax(scores) @ V_block
    │
    └─ 归一化输出
        ├─ o = o / l
        └─ lse = log(l) + m

输出 output [B,N,S,H], lse [B,N,S]
```

## 2. 算子接口

### 2.1 函数签名

```python
def diffusion_attention_fwd(
    query,       # [B, N, S, H]     float32
    key,         # [B, N_kv, S, H]  float32
    value,       # [B, N_kv, S, H]  float32
    mask,        # [S, S]           bool
    scale=1.0,
    enable_gqa=False,
) -> (output, lse)
```

### 2.2 参数说明

| 参数 | 类型 | 形状 | 必选 | 说明 |
|------|------|------|------|------|
| query | Tensor | [B, N, S, H] | 是 | Query，float32 |
| key | Tensor | [B, N_kv, S, H] | 是 | Key，float32 |
| value | Tensor | [B, N_kv, S, H] | 是 | Value，float32 |
| mask | Tensor | [S, S] | 是 | Attention mask，bool，True=保留 |
| scale | float | - | 否 | QK^T 缩放因子，默认 1.0 |
| enable_gqa | bool | - | 否 | 启用 GQA，默认 False |

### 2.3 返回值

| 输出 | 类型 | 形状 | 说明 |
|------|------|------|------|
| output | Tensor | [B, N, S, H] | float32，attention 输出 |
| lse | Tensor | [B, N, S] | float32，LogSumExp，用于反向传播 |

## 3. 计算公式

### 3.1 标准 Flash Attention

```
Attention(Q, K, V) = softmax(Q @ K^T * scale + mask) @ V
```

使用 online softmax 分块计算：

```
对于每个 row block r:
  m = -inf, l = 0, o = 0
  对于每个 column block c:
    s = Q[r] @ K[c]^T * scale
    s = mask(s)          # 被 mask 的位置设为 -1e6
    m_new = max(m, max(s))
    l_new = exp(m - m_new) * l + sum(exp(s - m_new))
    o = exp(m - m_new) * o + softmax(s) @ V[c]
    m = m_new, l = l_new
  o = o / l
  lse = log(l) + m
```

### 3.2 Grouped Query Attention (GQA)

GQA 模式下 `N_kv < N`，KV head 数量少于 Q head 数量。每个 KV head 被 `GROUP_SIZE = N / N_kv` 个 Q head 共享：

```
kv_head = n // GROUP_SIZE
```

### 3.3 Mask

mask 为 `[S, S]` 的 bool 张量，`True` 表示保留该位置，`False` 表示遮蔽（设为 `-1e6`）。

常见 mask 模式：
- **full**：全 True，无遮蔽
- **causal**：下三角为 True，上三角为 False
- **random**：随机 50%

## 4. 约束条件

- query/key/value 必须是 4D 张量，dtype 为 float32
- mask 必须是 2D 方阵 `[S, S]`，dtype 为 bool
- H 必须为 64 或 128
- GQA 时 `N % N_kv == 0`
- 非 GQA 时 `N == N_kv`

## 5. 实现架构

### 5.1 文件结构

```
src/
└── diffusion_attention.py    # 算子入口 + kernel
```

### 5.2 Kernel 设计

单一 kernel 实现完整前向计算：
- **3D grid**：[B, N, num_r] — 每个 program 处理一个 (batch, head, row block)
- **单阶段处理**：分块加载 Q/K/V → online softmax → 归一化 → 存储
- **无中间缓冲区**：所有计算在寄存器中完成

### 5.3 关键实现细节

#### tl.static_range 强制编译期展开

在 Ascend 上，`tl.dot` 在运行时 `for` 循环中会产生错误结果（bishengir 编译器 bug）。使用 `tl.static_range` 强制编译期展开循环，使每个 `tl.dot` 成为独立调用，确保正确性：

```python
# 错误（运行时循环）
for idx_c in range(num_c):
    block_s = tl.dot(block_q, block_k_t)  # 结果错误

# 正确（编译期展开）
for idx_c in tl.static_range(0, num_c):
    block_s = tl.dot(block_q, block_k_t)  # 结果正确
```

#### K 的连续加载 + tl.trans

在 Ascend 上，`tl.dot` 的第二个输入使用非连续索引加载时会产生错误结果。连续加载 K 为 `[BLOCK_C, H]`，然后在寄存器中使用 `tl.trans` 转置为 `[H, BLOCK_C]`，确保精度：

```python
block_k = tl.load(ptr_k, mask=mask_k, other=0.0)  # 连续加载
block_k_t = tl.trans(block_k)  # 寄存器中转置
block_s = tl.dot(block_q, block_k_t)  # 正确
```

#### 3D grid 模式

使用 3D grid `(B, N, num_r)` 代替 1D grid-stride loop，避免跨 head 的状态污染。

### 5.4 BLOCK_SIZE 配置

使用 `@triton.autotune` 自动选择最优配置：

| 配置 | BLOCK_R | BLOCK_C | 优化选项 | 适用场景 |
|------|---------|---------|---------|---------|
| 小 shape | 64 | 64 | multibuffer, tile_mix | 序列长度 S ≤ 64 |
| 大 shape | 64 | 128 | multibuffer, tile_mix | 序列长度 S > 64 |

Autotune 会根据 `key=["N", "S", "H"]` 自动选择最快配置。

## 6. 精度说明

与 `torch_npu.npu_fusion_attention` 对比：

| 对比项 | 精度要求 | 状态 |
|--------|---------|------|
| output (fp32) | rtol=1e-2, atol=1e-2 | ✅ 通过 |
| lse (fp32) | rtol=1e-5, atol=1e-5 | ✅ 通过 |

自研实现与 NPU 原生算子在所有测试 shape 和 mask 类型下精度完全一致。

## 7. 性能特征

### 7.1 典型性能数据

Ascend 950PR，fp32 输入，与 `npu_fusion_attention` 对比：

| Shape | 元素数 | Triton (ms) | NPU (ms) | 耗时加速比 (npu/triton) |
|-------|--------|------------|---------|------------------------|
| (1, 4, 64, 64) | 16K | 0.009 | 0.010 | 1.11x |
| (4, 16, 512, 64) | 2.1M | 0.490 | 0.233 | 0.47x |
| (4, 32, 1024, 128) | 16.8M | 5.16 | 3.19 | 0.62x |

### 7.2 性能分析

- 小 shape（16K）：Triton 与 NPU 性能相当，kernel launch 开销主导
- 中 shape（2.1M）：NPU 快 ~2x，CANN 预编译优势
- 大 shape（16.8M）：NPU 快 ~1.6x，NPU 原生算子在内存带宽利用率上有优势

### 7.3 Autotune 效果

| Shape | Autotune 选择配置 | 性能提升 |
|-------|------------------|---------|
| 小 shape | BLOCK_C=64 | 相比 BLOCK_C=128 快 36% |
| 大 shape | BLOCK_C=128 + multibuffer | 相比 BLOCK_C=64 快 8% |

## 8. 测试

### 8.1 精度测试

```bash
cd tests
pytest test_accuracy_diffusion_attention.py -v
```

### 8.2 性能测试

```bash
cd tests
python test_benchmark_diffusion_attention.py
```

性能测试结果保存到 `../perf_time/` 和 `../perf_bandwidth/` 目录。
