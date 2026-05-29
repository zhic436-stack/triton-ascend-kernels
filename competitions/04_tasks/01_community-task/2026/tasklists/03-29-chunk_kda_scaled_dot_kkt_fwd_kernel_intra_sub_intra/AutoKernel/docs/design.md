# chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra 算子设计文档

## 1 需求分析

### 1.1 算子现状分析

本算子来源于 vLLM 社区 `vllm/model_executor/layers/fla/ops/kda.py` 中的 `chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra`，是 FLA（Flash Linear Attention）模块中 KDA（Key-Dependent Attention）前向计算的核心子算子。

该算子用于在 chunk 内部（intra-chunk）计算 scaled dot-product 注意力的子块（sub-intra）部分，具体完成 query 与 key 之间带 gate 衰减的点积运算，输出注意力矩阵 A 和缩放后的注意力矩阵 Aqk。该计算属于因果注意力（causal attention），通过下三角掩码保证只关注当前及之前位置。

GPU 版本基于 Triton 实现，利用 `tl.make_block_ptr` 进行分块加载，通过显式循环逐列计算点积并写回。当前 GPU 版本支持：

- 数据类型：float32
- 变长序列（IS_VARLEN）和定长序列两种模式
- 分块参数可配置：BT（chunk 大小）、BC（子块大小）、BK（K 维分块大小）

**算子数学原理：**

本算子计算 chunk 内 sub-intra 块的带 gate 衰减的 scaled dot-product 注意力。给定 query $q$、key $k$、gate $g$ 和缩放因子 $\beta$，对于子块内位置 $i$ 和 $j$，核心公式为：

$$
\tilde{k}_{j} = \beta_j \cdot k_j
$$

$$
\text{ktg}_{i,j} = \tilde{k}_j \cdot \exp(g_i - g_j)
$$

$$
A[i, j] = \sum_{d} \tilde{k}_{i,d} \cdot \text{ktg}_{j,d}, \quad \text{subject to } i > j \text{ (严格下三角)}
$$

$$
Aqk[i, j] = \text{scale} \cdot \sum_{d} q_{i,d} \cdot \text{ktg}_{j,d}, \quad \text{subject to } i \geq j \text{ (含对角线)}
$$

其中 gate 衰减因子 $\exp(g_i - g_j)$ 使得距离越远的位置衰减越大，实现了 key-dependent 的局部注意力机制。

**算子整体计算流程：**

```
┌─────────────────────────────────────────────────────────────┐
│                    输入 q, k, g, beta                         │
└────────────────────────────┬────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────┐
│         按 (i_t, i_i, i_bh) 三维网格并行分配任务              │
│         i_t: chunk索引  i_i: 子块索引  i_bh: batch×head      │
└────────────────────────────┬────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────┐
│           边界检查：offset >= T 则 early return                │
└────────────────────────────┬────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────┐
│      加载当前子块 q[BC, BK], k[BC, BK], g[BC, BK], beta[BC]  │
└────────────────────────────┬────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────┐
│              Beta 缩放: k = k * beta[:, None]                 │
└────────────────────────────┬────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────┐
│          逐列循环 j = 0 ... min(BC, T-offset)-1              │
│  ┌─────────────────────────────────────────────────────┐    │
│  │  加载 k[j,:], g[j,:]                                 │    │
│  │  计算 ktg = k[j] * exp(g_block - g[j])  (gate衰减)   │    │
│  │  A[:,j]   = sum(k_scaled * ktg, axis=1)  掩码 i > j  │    │
│  │  Aqk[:,j] = sum(q * ktg, axis=1) * scale 掩码 i >= j │    │
│  │  写回 A[...,j], Aqk[...,j]                           │    │
│  └─────────────────────────────────────────────────────┘    │
└────────────────────────────┬────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────┐
│                      输出 A, Aqk                              │
└─────────────────────────────────────────────────────────────┘
```

### 1.2 算子原型

| 名称 | 类别 | dtype | shape | 介绍 |
|------|------|-------|-------|------|
| q | 输入 | float32 | [B, T, H, K] | Query 张量 |
| k | 输入 | float32 | [B, T, H, K] | Key 张量 |
| g | 输入 | float32 | [B, T, H, K] | Gate/衰减因子张量 |
| beta | 输入 | float32 | [B, T, H] | Key 缩放因子 |
| scale | 输入 | float (标量) | - | 缩放因子，通常为 1/sqrt(K) |
| cu_seqlens | 输入(可选) | int32 | [N+1] | 变长序列的累积长度（IS_VARLEN=True 时使用） |
| chunk_indices | 输入(可选) | int32 | [num_chunks, 2] | 变长序列的 chunk 索引映射 |
| T | 输入 | int (标量) | - | 序列长度 |
| H | 输入 | tl.constexpr | - | 注意力头数 |
| K | 输入 | tl.constexpr | - | 每头特征维度 |
| BT | 输入 | tl.constexpr | - | Chunk 大小（时间维分块） |
| BC | 输入 | tl.constexpr | - | 子块大小（sub-intra 分块） |
| BK | 输入 | tl.constexpr | - | K 维分块大小 |
| IS_VARLEN | 输入 | tl.constexpr (bool) | - | 是否为变长序列模式 |
| A | 输出 | float32 | [B, T, H, BT] | 注意力矩阵（beta 缩放后的点积） |
| Aqk | 输出 | float32 | [B, T, H, BT] | 缩放注意力矩阵（query-key 点积） |

### 1.3 相关约束

- BK >= K，即 K 维分块大小需覆盖完整特征维度
- BC <= BT，子块大小不超过 chunk 大小
- BT 需能整除序列长度 T（定长模式下）
- IS_VARLEN 为 True 时，cu_seqlens 和 chunk_indices 不能为 None
- 输入张量内存布局为 [B, T, H, K]，即 batch、time、head、feature 四维连续存储

## 2 需求详细设计

### 2.1 需求总体设计

本算子需在昇腾 Atlas A3 设备上基于 Triton-Ascend 框架实现，与 GPU 版本 Triton 算子功能完全对齐。

**设计目标：**

- 功能对齐：支持定长和变长序列两种模式，计算结果与 GPU 版本保持一致
- 精度达标：三方精度比对（NPU vs GPU vs FP64 golden），最大相对误差比 ≤ 2，平均相对误差比和均方根误差比 ≤ 1.2
- 性能达标：算子执行时间 ≤ 11.457us

**Grid 设计：**

三维并行网格 `(num_chunks, BT // BC, B * H)`：
- `program_id(0)` → `i_t`：chunk 索引，总数为 `ceil(T / BT)`
- `program_id(1)` → `i_i`：子块索引，总数为 `BT // BC`
- `program_id(2)` → `i_bh`：batch × head 的联合索引

测试用例中 grid = (2, 4, 8)，对应 T=128, BT=64 → 2 chunks, BC=16 → 4 sub-blocks, B=2, H=4 → 8。

### 2.2 算子设计

**核心计算逻辑：**

每个 program 实例处理一个 [BC, BK] 的子块，具体步骤：

1. **索引计算**：根据 `i_t, i_i, i_bh` 计算当前子块在序列中的起始位置和偏移。变长模式下通过 `chunk_indices` 和 `cu_seqlens` 获取实际序列边界。

2. **边界检查**：若当前子块起始位置超过序列长度 T，直接返回。

3. **数据加载**：使用 `tl.make_block_ptr` 以 [BC, BK] 粒度加载 q、k、g 三个张量的子块数据。

4. **Beta 缩放**：将 k 子块乘以对应的 beta 值，`b_k = b_k * beta[:, None]`。

5. **逐列循环计算**：对子块内每一列 j（0 到 min(BC, T-offset)-1）：
   - 加载第 j 行的 key 向量 `b_kt` 和 gate 向量 `b_gk`
   - 计算带 gate 衰减的 key：`b_ktg = b_kt * exp(b_g - b_gk)`
   - 计算 A 矩阵列：`b_A = sum(b_k * b_ktg, axis=1)`，仅保留 `o_i > j` 的位置（严格下三角）
   - 计算 Aqk 矩阵列：`b_Aqk = sum(b_q * b_ktg, axis=1) * scale`，保留 `o_i >= j` 的位置（含对角线）
   - 将结果写回 A 和 Aqk 的对应位置

**数据访问模式：**

- q, k, g 以 block pointer 方式加载 [BC, BK] 块，stride 为 (H*K, 1)
- beta 以一维指针方式加载，stride 为 H
- A, Aqk 以一维指针方式逐列写入，stride 为 H*BT
- 循环内的 k[j,:] 和 g[j,:] 以行指针方式逐行加载

### 2.3 算子约束限制

- 目标硬件：昇腾 Atlas A3 设备
- CANN 版本：8.5.0
- 框架：Triton-Ascend
- 数据类型：支持 Triton-Ascend API 已支持的数据类型，满足测试脚本的数据类型和输入场景
- BC 必须为 2 的幂次（NPU 向量对齐要求）
- BK 必须 >= K

## 3 可维可测分析

### 3.1 精度标准

采用三方精度比对方案：

- **Golden 基准**：GPU 端 float64 计算结果
- **GPU 参照**：GPU 端 float32 计算结果
- **NPU 被测**：NPU 端 float32 计算结果

**判定标准（A 和 Aqk 两个输出均需满足）：**

| 指标 | 计算方式 | 通过阈值 |
|------|---------|---------|
| 最大相对误差比 | max_rel_err(NPU) / max_rel_err(GPU) | ≤ 2.0 |
| 平均相对误差比 | mean_rel_err(NPU) / mean_rel_err(GPU) | ≤ 1.2 |
| 均方根误差比 | rmse(NPU) / rmse(GPU) | ≤ 1.2 |

其中相对误差计算为 `|output - golden| / (|golden| + 1e-7)`。

### 3.2 性能标准

| 指标 | 目标值 |
|------|--------|
| 算子执行时间 | ≤ 11.457 us |
