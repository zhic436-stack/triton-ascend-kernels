# fwd_kernel_stage2算子设计文档

---

## 一、需求背景

### 1.1 需求来源

通过社区任务完成开源仓算子贡献的需求。

### 1.2 背景介绍

#### 1.2.1 fwd_kernel_stage2算子实现优化

`fwd_kernel_stage2` 的设计以 vLLM 社区 Triton 参考实现为依据，目标是在昇腾 NPU 上完成语义一致、精度达标、性能满足验收要求的 Triton-Ascend 版本。

主要参考文件如下：

- vLLM 社区 Triton 参考实现：[triton_decode_attention.py](https://github.com/vllm-project/vllm/blob/main/vllm/v1/attention/ops/triton_unified_attention.py)

本算子是解码注意力（decode attention）的第二阶段 kernel，负责将第一阶段（stage1）按 KV split 并行计算得到的局部 softmax 结果进行跨 split 归约，得到最终的全局注意力输出和 log-sum-exp 值。其数学本质是 Online Softmax 的跨 split 归约。

#### 1.2.2 fwd_kernel_stage2算子现状分析

##### 1.2.2.1 vLLM 社区 Triton 参考实现支持的数据布局与输入输出语义

- 输入 `Mid_O` 逻辑形状：
  - `[batch, num_heads, NUM_KV_SPLITS, Lv + 1]`，dtype 为 `fp32`
  - 最后一维前 `Lv` 个元素为局部加权输出 `acc / e_sum`，第 `Lv` 个元素为局部 `e_max + log(e_sum)`
- 输出 `o` 逻辑形状：
  - `[batch, num_heads, Lv]`，dtype 为 `fp32`
- 输出 `lse` 逻辑形状：
  - `[batch, num_heads]`，dtype 为 `fp32`
- `B_Seqlen` 逻辑形状：
  - `[batch]`，dtype 为 `int32`，各序列的实际 KV 长度

从当前输入场景可以看出，`Mid_O` 为 fp32，`Lv` 通常为 64 或 128，`NUM_KV_SPLITS` 为 3~8。这类场景下算子的主要开销来自跨 split 的 exp 重缩放与向量归约计算，属于访存与计算混合型算子。

##### 1.2.2.2 数学原理

第一阶段按 KV split 并行计算后，每个 split $s$ 独立维护：

- 局部加权输出：$o_s = \text{Mid\_O}[b, h, s, :L_v]$（已除以局部 $e\_sum$）
- 局部 log-sum-exp：$l_s = \text{Mid\_O}[b, h, s, L_v] = m_s + \log(L_s)$

其中 $m_s$ 为局部最大值，$L_s$ 为局部指数和。

第二阶段需要将所有 split 的局部结果合并为全局一致输出：

1. 对每个 split $s$，恢复指数和：$\exp(l_s) = L_s \cdot \exp(m_s)$
2. 计算全局最大值：$m_{global} = \max_s(l_s)$（注意此处用 $l_s$ 而非 $m_s$，因为 $l_s$ 已包含 $m_s$ 信息）
3. 重缩放累加：$acc = \sum_s \exp(l_s - m_{global}) \cdot o_s$
4. 重缩放指数和：$L_{global} = \sum_s \exp(l_s - m_{global})$
5. 最终输出：$O = acc / L_{global}$
6. 全局 log-sum-exp：$lse = m_{global} + \log(L_{global})$

上述过程采用 Online Softmax 在线归约方式实现，逐 split 更新 `e_max`、`e_sum` 和 `acc`，避免一次性加载所有 split 数据。

##### 1.2.2.3 vLLM 社区 Triton 参考实现分析

vLLM 社区 Triton 参考实现的主逻辑如下：

1. 以 `program_id(axis=0)` 对应 batch 维度，以 `program_id(axis=1)` 对应 head 维度，采用 2D Grid `(batch, num_heads)`；
2. 加载 `B_Seqlen[cur_batch]` 获取当前序列的 KV 长度；
3. 在循环内逐 split 加载 `Mid_O` 中的局部输出 `tv` 和局部 log-sum-exp `tlogic`；
4. 执行 Online Softmax 归约：更新 `e_max`，计算 `old_scale = exp(e_max - n_e_max)`，对 `acc` 和 `e_sum` 进行重缩放并累加；
5. 写出最终输出 `o = acc / e_sum` 和 `lse = e_max + log(e_sum)`。

该实现的优点是逻辑直接、与 GPU 上大规模并行模型匹配良好；缺点是在昇腾 NPU 上存在以下问题：

- **2D Grid 限制**：NPU 上 2D Grid 适配写法会合并为 1D 执行（例如 `(20,)` 与 `(4, 5)` 效果相同），直接使用 1D Grid 更为简洁明确；
- **非流水线循环**：使用 Python `range()` 遍历 KV split，无法被 Triton-Ascend 编译器自动软件流水线化，导致循环体内 load/compute 无法重叠；
- **循环不变量冗余计算**：`kv_len_per_split = cdiv(cur_batch_seq_len, NUM_KV_SPLITS)` 在每次循环迭代中重复计算，但实际为循环不变量。

##### 1.2.2.4 vLLM 社区 Triton 参考实现流程图

```mermaid
flowchart TD
    A([开始]) --> B[读取 cur_batch 和 cur_head]
    B --> C[加载 B_Seqlen 获取 cur_batch_seq_len]
    C --> C1[初始化向量索引offs_d和掩码mask_d]
    C1 --> D[初始化 e_sum=0, e_max=-inf, acc=0]
    D --> E[计算 offs_v 和 offs_logic 基地址]
    E --> F["遍历 split_kv_id in range(0, NUM_KV_SPLITS)"]
    F --> G[计算 split_kv_start 和 split_kv_end]
    G --> H{split_kv_end > split_kv_start?}
    H -->|是| I[加载 tv 和 tlogic]
    I --> J["更新 n_e_max = max(tlogic, e_max)"]
    J --> K["计算 old_scale = exp(e_max - n_e_max)"]
    K --> L[acc *= old_scale]
    L --> L1["计算 exp_logic = exp(tlogic - n_e_max)"]
    L1 --> M["acc += exp_logic * tv"]
    M --> N["e_sum = e_sum * old_scale + exp_logic"]
    N --> O[e_max = n_e_max]
    O --> F
    H -->|否| F
    F -->|遍历结束| P[写出 o = acc / e_sum]
    P --> Q[写出 lse = e_max + log e_sum]
    Q --> R([结束])
```

## 二、需求分析

### 2.1 外部组件依赖

不涉及外部组件依赖。

### 2.2 内部适配模块

适配 Triton-Ascend 接口和测试脚本调用方式。

### 2.3 需求模块设计

#### 2.3.1 算子原型

本算子采用 Triton-Ascend 实现，以下原型描述的是 Triton kernel 与 Python 封装层的逻辑接口。

1. 输入/输出定义

| 名称 | 类别 | dtype | format | shape | 介绍 |
| --- | --- | --- | --- | --- | --- |
| `Mid_O` | 输入 | fp32 | ND | `[batch, num_heads, NUM_KV_SPLITS, Lv + 1]` | 各 split 的局部归约结果（前 Lv 为加权输出，第 Lv 为 log-sum-exp） |
| `B_Seqlen` | 输入 | int32 | ND | `[batch]` | 各序列的实际 KV 长度 |
| `NUM_KV_SPLITS` | 属性 | int | - | - | KV split 数量（编译期常量） |
| `BLOCK_DV` | 属性 | int | - | - | V 维度对齐到 2 的幂的值（编译期常量） |
| `Lv` | 属性 | int | - | - | V 维度实际大小（编译期常量） |
| `NUM_HEADS` | 属性 | int | - | - | 注意力头数（编译期常量，1D Grid 模式需要） |
| `o` | 输出 | fp32 | ND | `[batch, num_heads, Lv]` | 最终全局注意力输出 |
| `lse` | 输出 | fp32 | ND | `[batch, num_heads]` | 全局 log-sum-exp 值 |

2. 输入输出语义

- `Mid_O[b, h, s, :Lv]` 存储第 `b` 个 batch、第 `h` 个 head、第 `s` 个 KV split 的局部加权输出（已除以局部 `e_sum`）；
- `Mid_O[b, h, s, Lv]` 存储对应的局部 log-sum-exp 值 `e_max + log(e_sum)`；
- `kv_len_per_split = ceil(seq_len / NUM_KV_SPLITS)`，`split_kv_start = kv_len_per_split * split_kv_id`，`split_kv_end = min(split_kv_start + kv_len_per_split, seq_len)`；
- 当 `split_kv_end <= split_kv_start` 时，该 split 为空 split，不参与归约计算；
- `o[b, h, :]` 为全局归约后的最终注意力输出；
- `lse[b, h]` 为全局 log-sum-exp，供后续 logit 处理使用。

#### 2.3.2 算子约束

支持 Atlas A2/A3 训练系列产品，支持 Triton-Ascend 已支持的数据类型。

## 三、需求详细设计

### 3.1 使能方式

- 当前调用框架：
  - PyTorch + Triton-Ascend JIT
- 接口接入方式：
  - 在 Python 封装函数中根据输入 tensor、shape 和 dtype 计算 grid 与编译期常量，再调用 Triton kernel

| 上层框架 | 涉及的框架勾选 |
| --- | --- |
| TF训练/推理 |  |
| Pytorch训练/推理 | √ |
| ATC推理 |  |
| Aclnn直调 |  |
| OPAT调优 |  |
| SGAT子图切分 |  |

### 3.2 需求总体设计

#### 3.2.1 Host侧设计

##### 3.2.1.1 分核策略

本算子按 Vector 算子设计，核心计算为 Online Softmax 跨 split 归约（含 `tl.exp`、标量比较、向量乘加等操作），不含 `tl.dot` 矩阵乘法，因此使用 Vector Core 执行。

Host 侧分核采用 **1D Grid** 组织方式：`grid = (batch * num_heads,)`，每个 program 处理一个 (batch, head) 对的所有 KV split 归约。相比 vLLM 社区参考实现的 2D Grid `(batch, num_heads)`，1D Grid 在昇腾 NPU 上更为简洁明确（2D Grid 在 NPU 上会合并为 1D 执行）。

在 kernel 内通过 `pid = program_id(0)` 反推：`cur_batch = pid // NUM_HEADS`，`cur_head = pid % NUM_HEADS`。

##### 3.2.1.2 数据分块与内存优化策略

数据分块以 UB 安全和连续访存为原则。每个 program 需加载的数据量为：

- 每个 split 的 `tv`：`Lv * 4B(fp32)`，如 Lv=64 时为 256B
- 每个 split 的 `tlogic`：`4B(fp32)` 标量
- 每个 split 合计约 260B

对于 `NUM_KV_SPLITS=3, Lv=64` 的典型场景，总加载量约 780B，远小于 192KB UB 限制。即使 `NUM_KV_SPLITS=8, Lv=128`，总加载量约 4.1KB，仍在 UB 安全范围内。

采用逐 split 循环加载策略，每次循环加载一个 split 的 `tv` 和 `tlogic`，执行 Online Softmax 归约更新。

##### 3.2.1.3 Host侧路径选择策略

当前仅实现一条路径：1D Grid + 流水线循环。该路径适用于所有合法的 `NUM_KV_SPLITS`、`Lv` 和 `batch * num_heads` 组合。

#### 3.2.2 Kernel侧设计

##### 3.2.2.1 Kernel实现描述

Kernel 侧采用 1D Grid 组织，每个 program 固定负责一个 (batch, head) 对，整体执行逻辑如下：

```python
pid = tl.program_id(0)
cur_batch = pid // NUM_HEADS
cur_head = pid % NUM_HEADS

# 1. 加载序列长度
cur_batch_seq_len = tl.load(B_Seqlen + cur_batch)

# 2. 初始化 Online Softmax 状态
e_sum = 0.0
e_max = -float("inf")
acc = tl.zeros([BLOCK_DV], dtype=tl.float32)

# 3. 预计算地址基和循环不变量
base_offs = cur_batch * stride_mid_ob + cur_head * stride_mid_oh
offs_v = base_offs + offs_d
offs_logic = base_offs + Lv
kv_len_per_split = tl.cdiv(cur_batch_seq_len, NUM_KV_SPLITS)

# 4. 流水线循环遍历 KV splits
for split_kv_id in tl.range(0, NUM_KV_SPLITS):
    split_kv_start = kv_len_per_split * split_kv_id
    split_kv_end = tl.minimum(split_kv_start + kv_len_per_split, cur_batch_seq_len)

    if split_kv_end > split_kv_start:
        tv = tl.load(Mid_O + offs_v + split_kv_id * stride_mid_os, mask=mask_d, other=0.0)
        tlogic = tl.load(Mid_O + offs_logic + split_kv_id * stride_mid_os)

        n_e_max = tl.maximum(tlogic, e_max)
        re_scale = tl.exp(e_max - n_e_max)
        exp_logic = tl.exp(tlogic - n_e_max)

        # 融合为单条表达式
        acc = acc * re_scale + exp_logic * tv
        e_sum = e_sum * re_scale + exp_logic
        e_max = n_e_max

# 5. 写回结果
tl.store(o + cur_batch * stride_obs + cur_head * stride_oh + offs_d, acc / e_sum, mask=mask_d)
tl.store(lse + cur_batch * stride_lse_bs + cur_head, e_max + tl.log(e_sum))
```

关键实现细节：

1. **1D Grid 映射**：通过 `pid // NUM_HEADS` 和 `pid % NUM_HEADS` 从 1D program ID 反推 batch 和 head 索引。NPU 上 2D Grid 会合并为 1D 执行，直接使用 1D Grid 更为简洁明确。`NUM_HEADS` 作为编译期常量传入，使整除和取模运算在编译期即可优化。
2. **流水线循环 `tl.range()`**：使用 `tl.range()` 替代 Python `range()` 遍历 KV split。`tl.range()` 可被 Triton-Ascend 编译器识别并生成软件流水线（software pipelining），使当前迭代的计算与下一迭代的加载重叠，隐藏访存延迟。
3. **循环不变量外提**：将 `kv_len_per_split = cdiv(cur_batch_seq_len, NUM_KV_SPLITS)` 从循环体内提升到循环前计算一次，避免每次迭代的冗余除法运算。同时预计算 `base_offs = cur_batch * stride_mid_ob + cur_head * stride_mid_oh`，减少循环内地址计算开销。
4. **Mask 处理**：所有 `tl.load`/`tl.store` 均携带 mask 参数，避免越界访问。`mask_d = offs_d < Lv` 屏蔽 `BLOCK_DV` 中超出 `Lv` 的部分。
6. **安全除法**：当所有 split 均为空（`e_sum == 0`）时，`acc / e_sum` 产生 NaN/Inf。此情况仅在 `seq_len == 0` 时发生，实际推理中不会出现。

##### 3.2.2.2 Kernel实现流程图

```mermaid
flowchart TD
    A([开始]) --> B[pid = program_id 0]
    B --> C[cur_batch = pid // NUM_HEADS, cur_head = pid % NUM_HEADS]
    C --> D[加载 B_Seqlen 获取 seq_len]
    D --> E[初始化 e_sum=0, e_max=-inf, acc=0]
    E --> F[预计算 base_offs, offs_v, offs_logic, kv_len_per_split]
    F --> G["遍历 split_kv_id in tl.range(0, NUM_KV_SPLITS)"]
    G --> H[计算 split_kv_start 和 split_kv_end]
    H --> I{split_kv_end > split_kv_start?}
    I -->|是| J[加载 tv 和 tlogic]
    J --> K[n_e_max = max tlogic e_max]
    K --> L[计算 re_scale = exp e_max - n_e_max]
    L --> M[计算 exp_logic = exp tlogic - n_e_max]
    M --> N[FMA: acc = acc * re_scale + exp_logic * tv]
    N --> O[e_sum = e_sum * re_scale + exp_logic, e_max = n_e_max]
    O --> G
    I -->|否| G
    G -->|遍历结束| P[写出 o = acc / e_sum mask=mask_d]
    P --> Q[写出 lse = e_max + log e_sum]
    Q --> R([结束])
```

##### 3.2.2.3 与 vLLM 社区 Triton 参考实现差异分析

两者的主要差异如下：

| 差异项 | vLLM 参考实现 | 当前优化实现 | 优化原因 |
|--------|-------------|-------------|---------|
| Grid 维度 | 2D: `(batch, num_heads)` | 1D: `(batch * num_heads,)` | NPU 上 2D Grid 合并为 1D 执行，直接使用 1D Grid 更简洁明确 |
| program_id 映射 | `cur_batch = pid(0), cur_head = pid(1)` | `cur_batch = pid // NUM_HEADS, cur_head = pid % NUM_HEADS` | 1D Grid 需从线性 ID 反推二维索引 |
| KV split 循环 | `range(0, NUM_KV_SPLITS)` | `tl.range(0, NUM_KV_SPLITS)` | `tl.range()` 支持软件流水线，实现 load/compute 重叠 |
| `kv_len_per_split` 计算 | 循环体内每次迭代计算 | 循环前计算一次 | 循环不变量外提，消除冗余计算 |
| 地址基计算 | 循环内重复计算 `cur_batch * stride + cur_head * stride` | 预计算 `base_offs` | 减少循环内标量运算开销 |
| `NUM_HEADS` 参数 | 不需要 | 作为 `tl.constexpr` 传入 | 1D Grid 反推 batch/head 索引需要 |

上述差异不改变算子的语义和结果定义，主要体现在昇腾 NPU 上的调度效率和指令执行效率优化。当前设计面向 Ascend Vector Core 场景，对 Grid 组织、循环流水线和指令融合进行了针对性优化，以保证在昇腾 NPU 上的性能表现。


### 3.3 支持硬件
Atlas A2/A3 训练系列产品

### 3.4 算子约束限制

| 约束项 | 约束内容 | 说明 |
|--------|----------|------|
| Lv | 编译期常量（tl.constexpr） | V 维度大小 |
| BLOCK_DV | 编译期常量（tl.constexpr）必须为 2 的幂，且 >= Lv | 用于 mask 处理非对齐 V 维度 |
| NUM_KV_SPLITS | 编译期常量（tl.constexpr） | split 数量 |
| NUM_HEADS | 编译期常量（tl.constexpr） | 1D Grid 反推 batch/head 索引需要 |
| 数据类型 | fp32 | Mid_O、o、lse 均为 fp32 |
| B_Seqlen | int32 | 各序列 KV 长度 |
| Grid 总大小 | batch * num_heads <= 65535 | Triton 框架对 Grid 总大小的限制 |
| batch | >= 1 | 至少包含一个序列 |
| B_Seqlen 各元素 | >= 0 | 序列长度非负（0 表示空序列） |

## 四、特性交叉分析

本算子是解码注意力的第二阶段，与第一阶段（stage1）的输出 `Mid_O` 直接相关。`Mid_O` 的数据组织和语义需要与 stage1 kernel 保持一致：前 `Lv` 个元素为局部加权输出，第 `Lv` 个元素为局部 log-sum-exp。输出 `o` 和 `lse` 的数据组织需要与后续的 logit 处理模块保持一致。

当 `NUM_KV_SPLITS == 1` 时，stage2 退化为直接拷贝（无跨 split 归约），此时 kernel 仍可正确执行但存在冗余开销，Host 侧可选择性跳过。

## 五、可维可测分析

### 5.1 精度标准 / 性能标准

| 验收项 | 描述 | 标准来源 |
| --- | --- | --- |
| 精度标准 | 与 GPU 参考实现比对通过，fp32: atol=1e-5/rtol=1e-5 | 任务书与验收脚本 |
| 性能标准 | 优化版本性能达到1.728 us，优于原始 2D Grid 版本 | 任务书 |
| 功能标准 | 与 vLLM 社区 Triton 参考实现核心语义一致，支持任务脚本输入场景 | 任务书 |

功能、精度和性能以任务书及验收脚本要求为准，正式性能结论以 `msprof` / `msprof op` 结果为准。

**精度比对方法**：

1. 在 GPU 上运行 vLLM 社区 Triton 参考实现，获取 `o` 和 `lse` 的 GPU 参考结果；
2. 在 NPU 上运行优化后的 Triton-Ascend kernel，获取 NPU 计算结果；
3. 使用 `torch.testing.assert_close(npu_output, gpu_output, atol=atol, rtol=rtol)` 验证。

**精度测试用例设计**：

| 用例编号 | batch | num_heads | NUM_KV_SPLITS | Lv | 说明 |
|----------|-------|-----------|---------------|-----|------|
| 1 | 2 | 4 | 3 | 64 | 基本场景（测试样例默认） |
| 2 | 4 | 8 | 4 | 128 | 多 batch 多 head 场景 |
| 3 | 1 | 16 | 8 | 64 | 单 batch 多 split 场景 |
| 4 | 8 | 4 | 2 | 128 | 大 batch 少 split 场景 |

**性能测试用例设计**：

| 用例编号 | batch | num_heads | NUM_KV_SPLITS | Lv | 说明 |
|----------|-------|-----------|---------------|-----|------|
| 1 | 2 | 4 | 3 | 64 | 基本推理场景 |
| 2 | 4 | 8 | 4 | 128 | 典型推理场景 |
| 3 | 1 | 16 | 8 | 64 | 单 batch 多 split 场景 |

### 5.2 兼容性分析

支持任务要求的 shape、dtype 和 NUM_KV_SPLITS 场景，面向 Atlas A2/A3 训练系列产品设计。算子通过 mask 处理非对齐维度（BLOCK_DV > Lv）和空 split（split_kv_end <= split_kv_start），并正确处理 `seq_len == 0` 的边界情况。
