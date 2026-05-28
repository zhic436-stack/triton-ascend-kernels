# _linear_attn_decode_kernel 算子设计文档

## 1. 需求分析

### 1.1 算子现状分析

`_linear_attn_decode_kernel` 是线性注意力解码阶段的核心 Triton 算子，用于在自回归生成时计算单个 token 的注意力输出，并更新 KV 缓存（key‑value 外积状态）。当前实现支持如下能力：

- **自适应分块策略**：根据特征维度 `D` 的大小自动切换执行路径：

  - 当 `D` 较小（`D ≤ 64`）时，采用全维度直接计算（无内部循环），将完整的 `q, k, v` 一次性加载，完成 `[D, D]` 外积运算与输出。
  - 当 `D` 较大（`D > 64`）时，沿列方向（value 维度）以 `BLOCK_SIZE=64` 为粒度循环处理，每次仅加载一个 `[D, BLOCK_SIZE]` 的列块完成局部外积与 cache 更新，并将对应列的输出直接写回，从而避免全外积带来的寄存器/共享内存压力，提升大维度场景的稳定性与硬件适配性。
- **KV 缓存管理**：支持外部传入的 `kv_cache` 张量（形状 `[slots, H, D, D]`），通过 `slot_idx` 指针定位每个 batch 对应的槽位。跳过 `slot_id == -1` 的 padding 位置，避免无效计算。缓存采用 float32 累加以保证长序列数值精度。
- **一维 grid 并行**：grid 设置为 `(B, H)`，每个 program 负责一个 batch‑head 的全部输出计算，消除了原 GPU 版本的 D 维度分块并行，简化控制逻辑，提升数据局部性。
- **纯 Triton 实现**：不依赖任何 GPU 专属 API，可平稳迁移至华为昇腾 NPU 等不同后端。

#### 1.1.1 数学原理
给定当前 token 的查询向量 $\mathbf{q} \in \mathbb{R}^D$，键向量 $\mathbf{k} \in \mathbb{R}^D$，值向量 $\mathbf{v} \in \mathbb{R}^D$，以及历史 key‑value 外积缓存矩阵 $\mathbf{S}_{\text{old}} \in \mathbb{R}^{D \times D}$。设衰减因子 $\gamma = \exp(-\text{slope}) \in (0, 1]$，则状态更新与注意力输出为：

$$
\mathbf{S}_{\text{new}} = \mathbf{k} \mathbf{v}^\top + \gamma \cdot \mathbf{S}_{\text{old}}
$$

$$
\mathbf{o} = \mathbf{S}_{\text{new}}^\top \mathbf{q} \quad \text{即} \quad o_j = \sum_{i=1}^{D} q_i \cdot (\mathbf{S}_{\text{new}})_{i,j}
$$

该过程将每个 head 的计算复杂度从 $\mathcal{O}(N)$ 降为 $\mathcal{O}(D^2)$（$N$ 为序列长度），解码时只需常数级状态更新。
算子整体流程如下图所示：

```mermaid
graph TD
    A[输入指针与常量] --> B["获取程序ID: pid_b, pid_h"]
    B --> C["加载 slot_id = slot_idx[pid_b]"]
    C --> D{"slot_id == -1 ?"}
    D -- 是 --> END[return]
    D -- 否 --> E["加载衰减: decay = exp(-slope_rate[pid_h])"]
    E --> F["计算基础偏移: qkv_base = pid_b * qkv_b_stride + pid_h * qkv_h_stride"]
    F --> G["生成全维掩码 d_offs / d_mask"]
    G --> H{"BLOCK_SIZE >= D ?"}
    H -- 是（小 D 路径） --> I[加载完整 q, k, v]
    I --> J["计算外积 kv_outer = k ⊗ v"]
    J --> K["加载完整 KV Cache 旧值 kv_old"]
    K --> L[更新并存储完整 KV Cache]
    L --> M["计算完整输出 out = sum(q * kv_new, axis=0)"]
    M --> N[存储完整输出]
    N --> END
    H -- 否（大 D 路径） --> O[加载完整 q, k]
    O --> P[循环 col_start 步长 BLOCK_SIZE]
    P --> Q["加载 v_block (列块)"]
    Q --> R["计算外积块 outer_block = k ⊗ v_block"]
    R --> S["加载 KV Cache 对应列块 kv_old_block"]
    S --> T[更新并存储该列块 cache]
    T --> U["计算该列输出 contrib = sum(q * kv_new_block, axis=0)"]
    U --> V[存储该列输出]
    V --> W{"还有下一列?"}
    W -- 是 --> P
    W -- 否 --> END
```

### 1.2 算子原型

#### 输入参数
| 名称 | 类别 | dtype | shape | 介绍 |
|------|------|-------|-------|------|
| q_ptr | 输入 | fp16/bf16/fp32 | [B, H, D] | 当前 token 的 query 张量，内存连续 |
| k_ptr | 输入 | fp16/bf16/fp32 | [B, H, D] | 当前 token 的 key 张量 |
| v_ptr | 输入 | fp16/bf16/fp32 | [B, H, D] | 当前 token 的 value 张量 |
| kv_cache_ptr | 输入 | fp16/bf16/fp32 | [slots, H, D, D] | KV 缓存池，存储历史 key‑value 外积。slot 维度可远大于 B |
| slope_rate | 输入 | fp16/bf16/fp32 | [H] | 每头衰减率（正数，核内计算 exp(-slope)） |
| slot_idx | 输入 | int32/int64 | [B] | 每个 batch 对应的 cache 槽位索引，-1 表示 padding 需跳过 |
| qkv_b_stride | 属性 | int | 标量 | Q/K/V 张量在 batch 维度的步幅 |
| qkv_h_stride | 属性 | int | 标量 | Q/K/V 张量在 head 维度的步幅 |
| cache_b_stride | 属性 | int | 标量 | KV cache 在 slot 维度的步幅 |
| cache_h_stride | 属性 | int | 标量 | KV cache 在 head 维度的步幅 |
| cache_d0_stride | 属性 | int | 标量 | KV cache 在外积行（Key 维度）的步幅 |
| cache_d1_stride | 属性 | int | 标量 | KV cache 在外积列（Value 维度）的步幅 |
| D | tl.constexpr | int32 | 标量 | Query/Key/Value 的特征维度 |
| BLOCK_SIZE | tl.constexpr | int32 | 标量 | 原 GPU 版 D 维度分块大小（优化后未使用） |
| pad_slot_id | tl.constexpr | int32 | 标量 | 原 GPU 版用于标识无效槽位的值（优化后移除，固定为 -1） |

#### 输出参数
| 名称 | 类别 | dtype | shape | 介绍 |
|------|------|-------|-------|------|
| kv_cache_ptr | 输出 | fp16/bf16/fp32 | [slots, H, D, D] | KV 缓存池，更新 key‑value 外积。 |
| output_ptr | 输出 | fp16/bf16/fp32 | [B, H, D] | 输出的注意力结果张量 |
### 1.3 相关约束

- **D 维度整除性**：当使用大 D 分块路径时，不要求 `D` 能被 `BLOCK_SIZE` 整除，核内通过 `col_mask` 处理尾部列块。
- **缓存连续性**：为获得最佳访存效率，`kv_cache_ptr` 的最后两个维度（即 `cache_d0_stride` 和 `cache_d1_stride`）应保证步幅为 1（即外积矩阵行或列连续存储）。当前实现中，`cache_d1_stride` 通常为 1，`cache_d0_stride` 为 `D`，整体连续。
- **输入输出约束**：`q_ptr`, `k_ptr`, `v_ptr`, `output_ptr` 在最后一个维度必须连续（stride = 1），以保障向量化加载。
- **数值精度**：KV cache 在外积累加过程中使用 float32 类型，以避免长序列下的精度损失。`slope_rate` 的 `exp` 计算在核内直接调用 `tl.exp`，无需特殊处理。
- **硬件无关性**：不依赖 CUDA 专有指令，使用标准 Triton 语言编写，可适配华为昇腾 NPU 等架构，但需满足对应后端的 Triton 支持版本。

## 2. 需求详细设计

### 2.1 算子设计

- **分核策略**：grid 采用二维形状 `(B, H)`。每个程序绑定一个 batch 和一个 head，独立处理该 head 下的全部 D 维计算。这避免了 D 维的碎片化并行，减少了程序启动和同步开销。
- **自适应执行路径**：根据宿主在 `input_data` 中填入的 `BLOCK_SIZE` 与 `D` 的关系，核内采用静态分支（`tl.constexpr` 条件）选择：
  - **小 D 全量路径**：当 `BLOCK_SIZE >= D` 时，直接加载完整 `q, k, v`，计算 `[D, D]` 外积，一步完成 cache 更新与输出。适合 `D<=64` 的常见配置。
  - **大 D 列分块路径**：当 `D > 64` 时，沿列方向循环，每次处理宽度为 `BLOCK_SIZE=64` 的列块。每轮迭代加载完整的 `q, k` 和对应列块的 `v_block`，计算部分外积，更新对应列块的 KV cache，并直接写出该列块的输出。无需维护全尺寸的 `[D, D]` 中间 Tensor，大幅降低寄存器与共享内存压力。
- **核内切分与访存**：
  - 所有加载/存储均基于 `d_offs`/`col_offs` 的偏移量和布尔掩码，保证尾部边界安全。
  - 外积计算利用 Triton 的广播语义：`k[:, None] * v[None, :]` 生成二维结果，随后通过 `tl.sum(q[:, None] * kv_new_block, axis=0)` 沿 key 维度归约得到输出列。
- **宿主侧预处理**：`launch_linear_attn_decode_kernel` 函数根据 `D` 的值动态设定 `BLOCK_SIZE`：
  - `D <= 64` → `BLOCK_SIZE = D`，触发小 D 全量路径；
  - `D > 64` → `BLOCK_SIZE = 64`，触发列分块路径。

### 2.2 优化思路与策略


| 优化维度   | 原方案（GPU 版本）                                   | 优化方案（新实现）                         | 收益说明                             |
| ---------- | ---------------------------------------------------- | ------------------------------------------ | ------------------------------------ |
| 并行粒度   | 3D grid`(B, H, D/BLOCK_SIZE)`，每个 block 处理部分 D | 2D grid`(B, H)`，每个 block 处理完整 D     | 消除碎片化读取，提升数据复用与局部性 |
| 大 D 支持  | 依赖 D 维分块并行，外积仍在局部计算，但需后续拼接    | 动态列分块：小 D 全量直接算，大 D 循环列块 | 避免寄存器爆炸，适应更广的 D 范围    |
| 接口设计   | 引入`pad_slot_id` 常量                               | 固定`slot_id == -1` 作为跳过标记           | 减少参数传递，降低接口复杂度         |
| 计算流水线 | 部分依赖外部重组（reshape）拼接输出                  | 每个程序直接写入完整输出或完整列块         | 消除后处理步骤，端到端更高效         |
| 硬件抽象   | 历史依赖 CUDA`capability >= 8.0`                     | 纯 Triton 标准操作，无专有 API             | 可无缝迁移至昇腾等 NPU 平台          |

### 2.3 支持硬件

- Atlas A2/A3 训练系列产品（华为昇腾 NPU）
- 其他支持 Triton 语言的后端（需满足标准浮点运算与基本掩码操作支持）

### 2.4 算子约束限制

- **D 维度上限**：大 D 路径下虽采用列分块，但每次仍需加载完整的 `q, k`（长度 D）和 `[D, BLOCK_SIZE]` 的外积块。当 D 极大（如 > 512）时，仍可能因寄存器分配失败导致编译错误或性能显著下降。建议 D ≤ 256，典型应用场景 D=64/128 可发挥最佳性能。
- **分块大小固定**：`BLOCK_SIZE` 在宿主侧固定为 64（大 D 场景），未提供自动调优机制。未来可通过 `triton.autotune` 针对不同硬件搜索最优值。
- **输入连续性**：所有输入指针指向的 Tensor 在最后一个维度必须连续（stride = 1），否则 `tl.load/store` 无法向量化，性能将严重劣化。
- **KV cache 数据类型**：为保证长序列累加精度，`kv_cache_ptr` 应保持 float32 类型且内维连续。若使用 fp16 会发生快速精度丢失，不推荐。

## 3. 可维可测分析

### 3.1 精度标准


| 验收标准 | 描述                                                                                                                                                            |
| -------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 精度指标 | 在与 GPU 参考实现对比时，float32 输入下最大绝对误差 ≤ 1e-3，最大相对误差 ≤ 1e-5。覆盖 D=64 和 D=128 两种规模，测试 batch 包含有效 slot 与 -1 padding 混合场景 |

### 3.2 性能标准


| 验收标准 | 描述                                                                                                                                                       |
| -------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 性能指标 | 在典型配置 [B=4, H=8, D=64] 和 其他场景下，单次 kernel 执行耗时满足产品定义的性能基线（基线值将结合昇腾硬件实测后制定，当前暂定 ≤ 前代算子耗时的 1.2 倍） |

*注：具体性能阈值将通过脚本在目标硬件上评测后固化，并随硬件能力迭代更新。*
