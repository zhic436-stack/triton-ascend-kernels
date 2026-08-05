# merge_attn_states_kernel算子设计文档

---

## 一、需求背景

### 1.1 需求来源

通过社区任务完成开源仓算子贡献的需求。

### 1.2 背景介绍

#### 1.2.1 merge_attn_states_kernel算子实现优化

`merge_attn_states_kernel` 的设计以 vLLM 社区 Triton 参考实现为依据，目标是在昇腾 NPU 上完成语义一致、精度达标、性能满足验收要求的 Triton-Ascend 版本。

主要参考文件如下：

- vLLM 社区 Triton 参考实现：[triton_unified_attention.py](https://github.com/vllm-project/vllm/blob/main/vllm/v1/attention/ops/triton_unified_attention.py)

本算子实现了 [FlashAttention-3 论文](https://www.arxiv.org/pdf/2501.01005) 第 2.2 节所述的注意力状态合并操作，用于将 prefix（上下文）和 suffix（新生成 token）两部分注意力结果合并为全局一致输出。在将注意力上下文划分为 Prefix 和 Suffix 两部分并分别完成局部注意力计算后，各部分的局部 softmax 结果需要通过 `merge_attn_states_kernel` 进行 跨部分归约，以合并两部分上下文信息，得到最终的全局注意力输出和 log-sum-exp 值。

#### 1.2.2 merge_attn_states_kernel算子现状分析

##### 1.2.2.1 vLLM 社区 Triton 参考实现支持的数据布局与输入输出语义

- 输入 `prefix_output` 逻辑形状：
  - `[NUM_TOKENS, NUM_HEADS, HEAD_SIZE]`，dtype 为 `fp32/fp16`
  - prefix 部分的局部注意力输出
- 输入 `prefix_lse` 逻辑形状：
  - `[NUM_HEADS, NUM_TOKENS]`，dtype 为 `fp32`
  - prefix 部分的 log-sum-exp 值
- 输入 `suffix_output` 逻辑形状：
  - `[NUM_TOKENS, NUM_HEADS, HEAD_SIZE]`，dtype 为 `fp32/fp16`
  - suffix 部分的局部注意力输出
- 输入 `suffix_lse` 逻辑形状：
  - `[NUM_HEADS, NUM_TOKENS]`，dtype 为 `fp32`
  - suffix 部分的 log-sum-exp 值
- 输出 `output` 逻辑形状：
  - `[NUM_TOKENS, NUM_HEADS, HEAD_SIZE]`，dtype 为 `fp32/fp16`
  - 合并后的全局注意力输出
- 输出 `output_lse` 逻辑形状：
  - `[NUM_HEADS, NUM_TOKENS]`，dtype 为 `fp32`
  - 合并后的全局 log-sum-exp 值

从当前输入场景可以看出，`prefix_output` 和 `suffix_output` 为 fp32/fp16，`HEAD_SIZE` 通常为 64 或 128。这类场景下算子的主要开销来自 exp 计算、标量缩放与向量乘加操作，属于访存与计算混合型算子。

##### 1.2.2.2 数学原理

对于每个 (token, head) 对，给定 prefix 和 suffix 两部分注意力结果：

- prefix 局部输出：$o_p = \text{prefix\_output}[t, h, :]$
- prefix 局部 log-sum-exp：$l_p = \text{prefix\_lse}[h, t]$
- suffix 局部输出：$o_s = \text{suffix\_output}[t, h, :]$
- suffix 局部 log-sum-exp：$l_s = \text{suffix\_lse}[h, t]$

合并过程如下：

1. 处理 FA2/FA3 不一致：若 $l_p$ 或 $l_s$ 为 $+\infty$，则转换为 $-\infty$（FA2 在空序列时返回 $+\infty$，FA3 返回 $-\infty$，统一为 $-\infty$）
2. 计算全局最大值：$m = \max(l_p, l_s)$
3. 计算指数值：$e_p = \exp(l_p - m)$，$e_s = \exp(l_s - m)$
4. 计算全局指数和：$E = e_p + e_s$
5. 计算缩放因子：$\alpha_p = e_p / E$，$\alpha_s = e_s / E$
6. 合并输出：$O = \alpha_p \cdot o_p + \alpha_s \cdot o_s$
7. 合并 log-sum-exp（可选）：$lse = \log(E) + m$

上述过程本质上是将两个 softmax 归约结果通过 log-sum-exp 加权合并为全局一致输出，保证数值稳定性（通过减去 max_lse 避免 exp 溢出）。

##### 1.2.2.3 vLLM 社区 Triton 参考实现分析

vLLM 社区 Triton 参考实现的主逻辑如下：

1. 以 `program_id(axis=0)` 对应 token 维度，以 `program_id(axis=1)` 对应 head 维度，采用 2D Grid `(num_tokens, num_query_heads)`；
2. 通过 `tl.num_programs(0)` 和 `tl.num_programs(1)` 获取 num_tokens 和 num_heads；
3. 支持 `prefill_tokens_with_context` 条件分支：对于不需要 prefix 上下文的 token，直接拷贝 suffix 输出；
4. 支持 FP8 量化输出：通过 `output_scale` 缩放并 clamp 到 FP8 范围；
5. 加载 prefix_lse 和 suffix_lse，处理 FA2/FA3 不一致；
6. 计算 max_lse、exp 值、缩放因子；
7. 加载 prefix_output 和 suffix_output 的向量数据，执行加权合并；
8. 写出合并后的 output 和可选的 output_lse。

该实现的优点是功能完整、与 GPU 上大规模并行模型匹配良好；缺点是在昇腾 NPU 上存在以下问题：

- **Grid 维度选择**：NPU 上 2D Grid 与 1D Grid 均可使用，本实现选用 1D Grid 组织方式，语义更为简洁明确；
- **`tl.num_programs()` 依赖**：vLLM 参考实现使用 `tl.num_programs(0)` 和 `tl.num_programs(1)` 分别获取两个维度的信息，在 1D Grid 模式下仅 `tl.num_programs(0)` 可用（返回 Grid 总大小），无法通过 `tl.num_programs(1)` 获取第2个维度的大小（num_heads），需新引入 `NUM_TOKENS` 和 `NUM_HEADS` 作为编译期常量传入；
- **条件分支移除**：`prefill_tokens_with_context` 条件分支，当前场景下所有 token 均需要合并操作，可简化；
- **FP8 支持移除**：当前昇腾 NPU 场景不涉及 FP8 量化输出，移除；
- **地址计算冗余**：`token_idx * num_heads * prefix_head_stride + head_idx * prefix_head_stride` 在 load/store 中重复计算，可预计算基地址。

##### 1.2.2.4 vLLM 社区 Triton 参考实现流程图

```mermaid
flowchart TD
    A([开始]) --> B["token_idx = program_id(0), head_idx = program_id(1)"]
    B --> C{token_idx < prefill_tokens_with_context?}
    C -->|否| D[直接拷贝 suffix 输出]
    D --> Z([结束])
    C -->|是| E[加载 prefix_lse 和 suffix_lse]
    E --> F["处理 FA2/FA3 不一致: inf → -inf"]
    F --> G["max_lse = max(p_lse, s_lse)"]
    G --> H["p_se = exp(p_lse - max_lse), s_se = exp(s_lse - max_lse)"]
    H --> I["out_se = p_se + s_se"]
    I --> J{OUTPUT_LSE?}
    J -->|是| K["output_lse = log(out_se) + max_lse"]
    K --> L[加载 prefix_output 和 suffix_output]
    J -->|否| L
    L --> M["p_scale = p_se / out_se, s_scale = s_se / out_se"]
    M --> N["output = prefix_output * p_scale + suffix_output * s_scale"]
    N --> O{USE_FP8?}
    O -->|是| P["output = clamp(output * 1/scale, FP8_MIN, FP8_MAX)"]
    P --> Q[写出 output]
    O -->|否| Q
    Q --> Z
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
| `prefix_output` | 输入 | fp32/fp16 | ND | `[NUM_TOKENS, NUM_HEADS, HEAD_SIZE]` | prefix 部分的局部注意力输出 |
| `prefix_lse` | 输入 | fp32 | ND | `[NUM_HEADS, NUM_TOKENS]` | prefix 部分的 log-sum-exp 值 |
| `suffix_output` | 输入 | fp32/fp16 | ND | `[NUM_TOKENS, NUM_HEADS, HEAD_SIZE]` | suffix 部分的局部注意力输出 |
| `suffix_lse` | 输入 | fp32 | ND | `[NUM_HEADS, NUM_TOKENS]` | suffix 部分的 log-sum-exp 值 |
| `HEAD_SIZE` | 属性 | int | - | - | 注意力头维度大小（编译期常量） |
| `PADDED_HEAD_SIZE` | 属性 | int | - | - | HEAD_SIZE 对齐到 2 的幂的值（编译期常量） |
| `OUTPUT_LSE` | 属性 | bool | - | - | 是否输出合并后的 log-sum-exp（编译期常量） |
| `NUM_HEADS` | 属性 | int | - | - | 注意力头数（编译期常量，1D Grid 模式需要） |
| `output` | 输出 | fp32/fp16 | ND | `[NUM_TOKENS, NUM_HEADS, HEAD_SIZE]` | 合并后的全局注意力输出 |
| `output_lse` | 输出 | fp32 | ND | `[NUM_HEADS, NUM_TOKENS]` | 合并后的全局 log-sum-exp 值（可选） |

2. 输入输出语义

- `prefix_output[t, h, :]` 存储第 `t` 个 token、第 `h` 个 head 的 prefix 局部注意力输出；
- `prefix_lse[h, t]` 存储对应的 prefix 局部 log-sum-exp 值；
- `suffix_output[t, h, :]` 存储第 `t` 个 token、第 `h` 个 head 的 suffix 局部注意力输出；
- `suffix_lse[h, t]` 存储对应的 suffix 局部 log-sum-exp 值；
- `output[t, h, :]` 为合并后的全局注意力输出；
- `output_lse[h, t]` 为合并后的全局 log-sum-exp 值（当 `OUTPUT_LSE=True` 时输出）。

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

本算子按 Vector 算子设计，核心计算为 log-sum-exp 加权合并（含 `tl.exp`、`tl.log`、标量除法、向量乘加等操作），不含 `tl.dot` 矩阵乘法，因此使用 Vector Core 执行。

Host 侧分核采用 **1D Grid** 组织方式。相比 vLLM 社区参考实现的 2D Grid `(num_tokens, num_heads)`，1D Grid 语义更为简洁明确。

**基础分核策略**：`grid = (num_tokens * num_heads,)`，每个 program 处理一个 (token, head) 对的合并计算。在 kernel 内通过 `pid = program_id(0)` 反推：`token_idx = pid // NUM_HEADS`，`head_idx = pid % NUM_HEADS`。

**分组分核策略**：当 `num_tokens * num_heads` 远大于物理 Vector Core 数量时（如 Ascend 910B4 为 40 个 Vector Core），基础策略会产生大量轻量 program，每个 program 仅处理一个 (token, head) 对的少量标量与向量运算，导致标量开销占比过高、硬件利用率不足。分组策略将多个 (token, head) 对合并到同一个 program 中处理：

- 引入编译期常量 `GROUP_SIZE`，表示每个 program 负责的 (token, head) 对数量
- Grid 设为 `(ceil(num_tokens * num_heads / GROUP_SIZE),)`，使 program 总数接近物理 Vector Core 数量
- Kernel 内通过 `tl.range(0, GROUP_SIZE)` 循环依次处理每组 (token, head) 对，循环内通过 `idx = pid * GROUP_SIZE + i` 计算线性索引，再反推 `token_idx` 和 `head_idx`
- `GROUP_SIZE` 的选取原则：使 `num_tokens * num_heads / GROUP_SIZE` 接近物理 Vector Core 数量，以充分利用硬件并行度，同时保证单 program 内有足够的向量计算量来摊薄标量开销
- 循环使用 `num_stages` 参数启用软件流水线，使不同迭代的 load/compute/store 能够重叠执行

##### 3.2.1.2 数据分块与内存优化策略

数据分块以 UB 安全和连续访存为原则。每个 program 需加载的数据量为：

- prefix_output 的一个 head 向量：`HEAD_SIZE * 4B(fp32)`，如 HEAD_SIZE=64 时为 256B
- suffix_output 的一个 head 向量：`HEAD_SIZE * 4B(fp32)`，如 HEAD_SIZE=64 时为 256B
- prefix_lse 标量：`4B(fp32)`
- suffix_lse 标量：`4B(fp32)`
- 合计约 520B

对于 `HEAD_SIZE=128` 的场景，总加载量约 1KB，远小于 192KB UB 限制。

每个 program 独立加载自己负责的 (token, head) 对的 prefix/suffix 数据，执行合并计算后写出结果。

##### 3.2.1.3 Host侧路径选择策略

当前仅实现一条路径：1D Grid + 分组分核策略。该路径适用于所有合法的 `NUM_TOKENS`、`NUM_HEADS` 和 `HEAD_SIZE` 组合。Host 侧根据 `num_tokens * num_heads` 与物理 Vector Core 数量的比值自动选择 `GROUP_SIZE`，当总任务量小于等于物理核数时退化为基础策略（`GROUP_SIZE=1`）。

#### 3.2.2 Kernel侧设计

##### 3.2.2.1 Kernel实现描述

Kernel 侧采用 1D Grid 组织，支持基础策略和分组策略两种模式。基础策略下每个 program 固定负责一个 (token, head) 对；分组策略下每个 program 通过 `tl.range` 循环处理 `GROUP_SIZE` 个 (token, head) 对。

**基础策略实现**：

```python
pid = tl.program_id(0)
token_idx = pid // NUM_HEADS
head_idx = pid % NUM_HEADS

# 1. 加载 prefix_lse 和 suffix_lse
p_lse = tl.load(prefix_lse + head_idx * NUM_TOKENS + token_idx)
s_lse = tl.load(suffix_lse + head_idx * NUM_TOKENS + token_idx)

# 2. 处理 FA2/FA3 不一致（使用 tl.where 避免标量条件分支）
p_lse = tl.where(p_lse == float("inf"), float("-inf"), p_lse)
s_lse = tl.where(s_lse == float("inf"), float("-inf"), s_lse)

# 3. 计算 max_lse 和 exp 值
max_lse = tl.where(p_lse > s_lse, p_lse, s_lse)
p_se = tl.exp(p_lse - max_lse)
s_se = tl.exp(s_lse - max_lse)
out_se = p_se + s_se

# 4. 可选输出 output_lse
if OUTPUT_LSE:
    out_lse = tl.log(out_se) + max_lse
    tl.store(output_lse + head_idx * NUM_TOKENS + token_idx, out_lse)

# 5. 预计算基地址
head_arange = tl.arange(0, PADDED_HEAD_SIZE)
head_mask = head_arange < HEAD_SIZE
prefix_base = token_idx * NUM_HEADS * prefix_head_stride + head_idx * prefix_head_stride
output_base = token_idx * NUM_HEADS * output_head_stride + head_idx * output_head_stride

# 6. 加载 prefix_output 和 suffix_output
p_out = tl.load(prefix_output + prefix_base + head_arange, mask=head_mask)
s_out = tl.load(suffix_output + prefix_base + head_arange, mask=head_mask)

# 7. 加权合并
p_scale = p_se / out_se
s_scale = s_se / out_se
out = p_out * p_scale + s_out * s_scale

# 8. 写回结果
tl.store(output + output_base + head_arange, out, mask=head_mask)
```

**分组策略实现**：

```python
pid = tl.program_id(0)
total = NUM_TOKENS * NUM_HEADS
head_arange = tl.arange(0, PADDED_HEAD_SIZE)
head_mask = head_arange < HEAD_SIZE

for i in tl.range(0, GROUP_SIZE, num_stages=4, loop_unroll_factor=4):
    idx = pid * GROUP_SIZE + i
    valid = idx < total  # 边界 mask，处理末尾不整除情况
    token_idx = tl.where(valid, idx // NUM_HEADS, 0)
    head_idx = tl.where(valid, idx % NUM_HEADS, 0)

    # 1. 加载 lse（带 mask 防止越界）
    p_lse = tl.load(prefix_lse + head_idx * NUM_TOKENS + token_idx,
                     mask=valid, other=float("-inf"))
    s_lse = tl.load(suffix_lse + head_idx * NUM_TOKENS + token_idx,
                     mask=valid, other=float("-inf"))

    # 2. 处理 FA2/FA3 不一致
    p_lse = tl.where(p_lse == float("inf"), float("-inf"), p_lse)
    s_lse = tl.where(s_lse == float("inf"), float("-inf"), s_lse)

    # 3. 计算 max_lse 和 exp 值
    max_lse = tl.where(p_lse > s_lse, p_lse, s_lse)
    p_se = tl.exp(p_lse - max_lse)
    s_se = tl.exp(s_lse - max_lse)
    out_se = p_se + s_se

    # 4. 可选输出 output_lse
    if OUTPUT_LSE:
        out_lse = tl.log(out_se) + max_lse
        tl.store(output_lse + head_idx * NUM_TOKENS + token_idx,
                 out_lse, mask=valid)

    # 5. 加载 output 向量（vec_mask = head_mask & valid）
    vec_mask = head_mask & valid
    p_out = tl.load(prefix_output
                     + token_idx * NUM_HEADS * prefix_head_stride
                     + head_idx * prefix_head_stride + head_arange,
                     mask=vec_mask, other=0.0)
    s_out = tl.load(suffix_output
                     + token_idx * NUM_HEADS * prefix_head_stride
                     + head_idx * prefix_head_stride + head_arange,
                     mask=vec_mask, other=0.0)

    # 6. 加权合并
    p_scale = p_se / out_se
    s_scale = s_se / out_se
    out = p_out * p_scale + s_out * s_scale

    # 7. 写回结果
    tl.store(output
             + token_idx * NUM_HEADS * output_head_stride
             + head_idx * output_head_stride + head_arange,
             out, mask=vec_mask)
```

关键实现细节：

1. **1D Grid 映射**：通过 `pid // NUM_HEADS` 和 `pid % NUM_HEADS` 从 1D program ID 反推 token 和 head 索引。本实现选用 1D Grid 组织方式，语义更为简洁明确。`NUM_HEADS` 作为编译期常量传入，使整除和取模运算在编译期即可优化。
2. **移除 `tl.num_programs()` 依赖**：vLLM 参考实现使用 `tl.num_programs(0)` 和 `tl.num_programs(1)` 分别获取两个维度的信息，在 1D Grid 模式下仅 `tl.num_programs(0)` 可用（返回 Grid 总大小），无法通过 `tl.num_programs(1)` 获取第2个维度的大小（num_heads）。新引入 `NUM_TOKENS` 和 `NUM_HEADS` 作为 `tl.constexpr` 编译期常量传入，既解决了 1D Grid 下的维度获取问题，又使编译器可以进行常量折叠优化。
3. **预计算基地址**：将 `prefix_base = token_idx * NUM_HEADS * prefix_head_stride + head_idx * prefix_head_stride` 和 `output_base = token_idx * NUM_HEADS * output_head_stride + head_idx * output_head_stride` 预计算，避免在 load/store 中重复计算地址偏移，减少标量运算开销。
4. **移除 `prefill_tokens_with_context` 条件分支**：当前场景下所有 token 均需要合并 prefix 和 suffix 的注意力结果，不需要 suffix-only 的快速路径。
5. **移除 FP8 支持**：当前昇腾 NPU 场景不涉及 FP8 量化输出，移除 `output_scale`、`FP8_MIN`、`FP8_MAX` 等参数。
6. **Mask 处理**：所有 `tl.load`/`tl.store` 均携带 mask 参数，避免越界访问。`head_mask = head_arange < HEAD_SIZE` 屏蔽 `PADDED_HEAD_SIZE` 中超出 `HEAD_SIZE` 的部分。分组策略下额外使用 `valid = idx < total` 边界 mask 处理末尾 program 的不整除情况，向量 load/store 使用 `vec_mask = head_mask & valid` 复合 mask。
7. **数值稳定性**：先减去 `max_lse` 再计算 exp，避免 exp 溢出；先计算缩放因子 `p_scale` 和 `s_scale`，再与输出向量相乘，避免先乘大数再除的精度损失。
8. **标量条件分支消除**：FA2/FA3 不一致处理（`inf → -inf`）使用 `tl.where` 替代 Python `if` 条件分支。在昇腾 NPU 的 Vector Core 上，标量 `if` 条件分支会导致标量流水线刷新，产生额外开销；`tl.where` 将条件判断转换为比较+选择指令，避免流水线中断。
9. **标量 `tl.maximum` 替换为 `tl.where`**：计算 `max_lse = max(p_lse, s_lse)` 时，使用 `tl.where(p_lse > s_lse, p_lse, s_lse)` 替代 `tl.maximum(p_lse, s_lse)`。当操作数为标量时，`tl.maximum` 在昇腾 NPU 上可能生成较重的指令序列，而 `tl.where` 映射为标量比较+选择路径，指令开销更低。
10. **分组策略的 `tl.range` 软件流水线**：分组 kernel 使用 `tl.range(0, GROUP_SIZE, num_stages=4, loop_unroll_factor=4)` 组织循环。`num_stages` 启用软件流水线，使相邻迭代的 load/compute/store 能够重叠执行，隐藏访存延迟；`loop_unroll_factor` 控制循环展开粒度，平衡指令缓存占用与流水线效率。`head_arange` 和 `head_mask` 在循环外预计算，避免每次迭代重复生成。

##### 3.2.2.2 Kernel实现流程图

```mermaid
flowchart TD
    A([开始]) --> B[pid = program_id 0]
    B --> C["token_idx = pid // NUM_HEADS, head_idx = pid % NUM_HEADS"]
    C --> D[加载 prefix_lse 和 suffix_lse]
    D --> E["处理 FA2/FA3 不一致: inf → -inf"]
    E --> F["max_lse = max p_lse s_lse"]
    F --> G["p_se = exp p_lse - max_lse, s_se = exp s_lse - max_lse"]
    G --> H["out_se = p_se + s_se"]
    H --> I{OUTPUT_LSE?}
    I -->|是| J["output_lse = log out_se + max_lse"]
    J --> K[预计算 prefix_base 和 output_base]
    I -->|否| K
    K --> L[加载 prefix_output 和 suffix_output]
    L --> M["p_scale = p_se / out_se, s_scale = s_se / out_se"]
    M --> N["output = prefix_output * p_scale + suffix_output * s_scale"]
    N --> O[写出 output]
    O --> P([结束])
```

##### 3.2.2.3 与 vLLM 社区 Triton 参考实现差异分析

两者的主要差异如下：

| 差异项 | vLLM 参考实现 | 当前优化实现 | 优化原因 |
|--------|-------------|-------------|---------|
| Grid 维度 | 2D: `(num_tokens, num_heads)` | 1D: `(num_tokens * num_heads,)` | 2D Grid 与 1D Grid 均可使用，本实现选用 1D Grid，语义更简洁明确 |
| program_id 映射 | `token_idx = pid(0), head_idx = pid(1)` | `token_idx = pid // NUM_HEADS, head_idx = pid % NUM_HEADS` | 1D Grid 需从线性 ID 反推二维索引 |
| 维度信息获取 | `tl.num_programs(0/1)` | `NUM_TOKENS/NUM_HEADS` 作为 `tl.constexpr` 传入 | 1D Grid 下仅 `tl.num_programs(0)` 可用，无法通过 `tl.num_programs(1)` 获取第2个维度大小；编译期常量可常量折叠 |
| `prefill_tokens_with_context` | 支持条件分支 | 移除 | 当前场景所有 token 均需合并，移除避免分支发散 |
| FP8 量化输出 | 支持 `output_scale`/`FP8_MIN`/`FP8_MAX` | 移除 | 当前 NPU 场景不涉及 FP8，减少编译开销和寄存器压力 |
| 地址计算 | load/store 中内联计算 | 预计算 `prefix_base`/`output_base` | 减少重复标量运算开销 |
| `NUM_HEADS` 参数 | 不需要 | 作为 `tl.constexpr` 传入 | 1D Grid 反推 token/head 索引需要 |
| `NUM_TOKENS` 参数 | 不需要 | 作为 `tl.constexpr` 传入 | lse 寻址需要 num_tokens 步长 |
| 分核策略 | 每个 program 处理 1 个 (token,head) 对 | 每个 program 通过 `tl.range` 循环处理 `GROUP_SIZE` 个 (token,head) 对 | 当总任务量远大于物理核数时，增大单 program 计算量，使 Grid 接近物理核数，提升硬件利用率并摊薄标量开销 |
| FA2/FA3 inf 处理 | Python `if` 条件分支 | `tl.where` 条件选择 | 标量 `if` 在 NPU Vector Core 上导致流水线刷新，`tl.where` 转为比较+选择指令避免中断 |
| max_lse 计算 | `tl.maximum(p_lse, s_lse)` | `tl.where(p_lse > s_lse, p_lse, s_lse)` | 标量操作数下 `tl.where` 映射为更轻量的比较+选择指令序列 |

上述差异不改变算子的语义和结果定义，主要体现在昇腾 NPU 上的调度效率和指令执行效率优化。当前设计面向 Ascend Vector Core 场景，对 Grid 组织、分组分核策略、标量条件分支消除、标量 max 指令选择和地址预计算进行了针对性优化，以保证在昇腾 NPU 上的性能表现。


### 3.3 支持硬件
Atlas A2/A3 训练系列产品

### 3.4 算子约束限制

| 约束项 | 约束内容 | 说明 |
|--------|----------|------|
| HEAD_SIZE | 编译期常量（tl.constexpr） | 注意力头维度大小 |
| PADDED_HEAD_SIZE | 编译期常量（tl.constexpr）必须为 2 的幂，且 >= HEAD_SIZE | 用于 mask 处理非对齐 head 维度 |
| OUTPUT_LSE | 编译期常量（tl.constexpr） | 是否输出合并后的 log-sum-exp |
| NUM_HEADS | 编译期常量（tl.constexpr） | 1D Grid 反推 token/head 索引需要 |
| NUM_TOKENS | 编译期常量（tl.constexpr） | lse 寻址步长需要 |
| GROUP_SIZE | 编译期常量（tl.constexpr） | 分组策略下每个 program 处理的 (token,head) 对数量，需使 Grid 总大小接近物理 Vector Core 数量 |
| 数据类型 | fp32/fp16 | prefix_output、suffix_output、output 支持 fp32/fp16 |
| lse 数据类型 | fp32 | prefix_lse、suffix_lse、output_lse 均为 fp32 |
| Grid 总大小 | num_tokens * num_heads <= 65535 | Triton 框架对 Grid 总大小的限制 |
| num_tokens | >= 1 | 至少包含一个 token |
| num_heads | >= 1 | 至少包含一个注意力头 |

## 四、特性交叉分析

本算子是注意力状态合并操作，`prefix_output` 和 `prefix_lse` 来自 prefix 部分的 flash attention 计算，`suffix_output` 和 `suffix_lse` 来自 suffix 部分的 flash attention 计算。输入的数据组织和语义需要与上游 flash attention kernel 保持一致。

`prefix_lse` 和 `suffix_lse` 的布局为 `[NUM_HEADS, NUM_TOKENS]`（head 在前、token 在后），而 `prefix_output` 和 `suffix_output` 的布局为 `[NUM_TOKENS, NUM_HEADS, HEAD_SIZE]`（token 在前、head 在后），两者在 head 和 token 维度的排列顺序不同，kernel 内寻址时需注意步长差异。

当 `prefix_lse == -inf` 且 `suffix_lse == -inf` 时（两个部分均为空），`out_se = 0`，此时 `p_scale` 和 `s_scale` 为 NaN，`output` 为 NaN。此情况仅在空序列时发生，实际推理中不会出现。

## 五、可维可测分析

### 5.1 精度标准 / 性能标准

| 验收项 | 描述 | 标准来源 |
| --- | --- | --- |
| 精度标准 | 与 GPU 参考实现比对通过，fp32: atol=1e-5/rtol=1e-5，fp16: atol=1e-3/rtol=1e-3 | 任务书与验收脚本 |
| 性能标准 | 优化版本性能达到 Torch 参考实现的性能阈值要求 | 任务书 |
| 功能标准 | 与 vLLM 社区 Triton 参考实现核心语义一致，支持任务脚本输入场景 | 任务书 |

功能、精度和性能以任务书及验收脚本要求为准，正式性能结论以 `msprof` / `msprof op` 结果为准。

**精度比对方法**：

1. 在 GPU 上运行 vLLM 社区 Triton 参考实现，获取 `output` 和 `output_lse` 的 GPU 参考结果；
2. 在 NPU 上运行优化后的 Triton-Ascend kernel，获取 NPU 计算结果；
3. 使用 `torch.testing.assert_close(npu_output, gpu_output, atol=atol, rtol=rtol)` 验证。

**精度测试用例设计**：

| 用例编号 | num_tokens | num_heads | HEAD_SIZE | OUTPUT_LSE | 说明 |
|----------|------------|-----------|-----------|------------|------|
| 1 | 4 | 8 | 64 | True | 基本场景 |
| 2 | 8 | 16 | 128 | True | 多 token 多 head 场景 |
| 3 | 2 | 32 | 64 | True | 多 head 场景 |
| 4 | 16 | 4 | 128 | False | 大 token 无 lse 输出场景 |

**性能测试用例设计**：

| 用例编号 | num_tokens | num_heads | HEAD_SIZE | OUTPUT_LSE | 说明 |
|----------|------------|-----------|-----------|------------|------|
| 1 | 4 | 8 | 64 | True | 基本推理场景 |
| 2 | 8 | 16 | 128 | True | 典型推理场景 |
| 3 | 2 | 32 | 64 | True | 多 head 场景 |

### 5.2 兼容性分析

支持任务要求的 shape、dtype 和 num_heads 场景，面向 Atlas A2/A3 训练系列产品设计。算子通过 mask 处理非对齐维度（PADDED_HEAD_SIZE > HEAD_SIZE），并正确处理 `lse == inf` 的 FA2 兼容性边界情况。
