# _correct_attn_cp_out_kernel算子设计文档

---

## 一、需求背景

### 1.1 需求来源

通过社区任务完成开源仓算子贡献的需求。

### 1.2 背景介绍

#### 1.2.1 _correct_attn_cp_out_kernel算子实现背景

`_correct_attn_cp_out_kernel`的设计以vLLM社区的Triton参考实现为依据，目标是在昇腾NPU上完成语义一致、精度达标的Triton-Ascend版本。

主要参考文件如下：

- vLLM社区Triton参考实现：[common.py](https://github.com/vllm-project/vllm/blob/main/vllm/v1/attention/ops/common.py)中的`_correct_attn_cp_out_kernel`

本算子用于在Context-Parallel（CP）分布式注意力计算场景中，对各rank上局部计算的注意力输出进行LSE（Log-Sum-Exp）校正。其数学本质是**基于All-Gathered LSE的注意力输出重缩放**。

#### 1.2.2 _correct_attn_cp_out_kernel算子现状分析

##### 1.2.2.1 vLLM社区Triton参考实现支持的数据布局与输入输出语义

- 输入`outputs`逻辑形状：
  - `[B, H, D]`，其中B为batch size，H为attention heads，D为head dimension
- 输入`lses`逻辑形状：
  - `[N, B, H]`，其中N为CP world_size（rank数量），B为batch size，H为attention heads
  - 存储各rank计算得到的局部log-sum-exp值
- 输出`new_output`逻辑形状：
  - `[B, H, D]`，校正后的注意力输出
- 输出`vlse`逻辑形状：
  - `[B, H]`，全局log-sum-exp值

##### 1.2.2.2 数学原理

在Cross-Parallel分布式注意力计算中，每个rank独立计算部分KV序列的注意力并产生：
- 局部注意力输出：`out_i`
- 局部log-sum-exp：`lse_i = log(sum(exp(q·k_j - max_k)))`

合并时需要对各rank的局部结果进行LSE校正：

1. **计算全局LSE**：
   - 首先对所有rank的lse进行NaN和Inf清洗：`lse = where((lse != lse) | (lse == inf), -inf, lse)`
   - 计算全局最大值：`lse_max = max(lse)`
   - 对lse进行重缩放：`lse_normalized = lse - lse_max`
   - 计算指数和：`lse_exp_sum = sum(exp(lse_normalized))` 或 `sum(exp2(lse_normalized))`
   - 计算全局LSE：`lse_final = log(lse_exp_sum) + lse_max` 或 `log2(lse_exp_sum) + lse_max`

2. **校正注意力输出**：
   - 获取当前rank的局部lse：`lse_tmp = lses[lse_idx]`
   - 计算缩放因子：`factor = exp(lse_tmp - lse_final)` 或 `exp2(lse_tmp - lse_final)`
   - 校正输出：`corrected_out = out * factor`

3. **最终输出**：
   - 校正后的输出需经过跨rank All-Reduce才能得到最终结果
   - 全局vlse用于后续计算

##### 1.2.2.3 vLLM社区Triton参考实现分析

vLLM社区Triton参考实现的主逻辑如下：

1. 以`program_id(axis=0)`对应batch索引，以`program_id(axis=1)`对应head索引；
2. 加载所有rank的LSE值：`lse = tl.load(lses_ptr + lse_offsets)`；
3. 对LSE进行NaN和Inf清洗，确保数值安全；
4. 计算全局LSE：
   - `lse_max = tl.max(lse)`，处理全inf情况置为0
   - `lse -= lse_max`进行重缩放
   - 根据IS_BASE_E选择exp或exp2，计算`lse_acc = tl.sum(lse_exp)`
   - `lse = tl.log(lse_acc) + lse_max`得到全局LSE
5. 将全局LSE写入vlse_ptr供后续使用；
6. 加载当前rank的局部lse_tmp，通过`lse_tmp - lse`计算缩放因子；
7. 对缩放因子同样进行NaN和Inf清洗；
8. 根据IS_BASE_E选择exp或exp2计算factor；
9. 加载原始输出并乘以factor进行校正；
10. 将校正后的输出写入new_output_ptr。

该实现的优点是逻辑清晰、与GPU大规模并行模型匹配良好；缺点是在昇腾NPU上需要确保所有tl.load/tl.store都携带正确的mask以满足越界访问零容错要求。

##### 1.2.2.4 vLLM社区Triton参考实现流程图

![mermaid-diagram-2026-04-22-220943.png](https://raw.gitcode.com/user-images/assets/8499256/e8324d14-f0d7-48a9-9266-d262b7f35896/mermaid-diagram-2026-04-22-220943.png 'mermaid-diagram-2026-04-22-220943.png')

## 二、需求分析

### 2.1 外部组件依赖

- vLLm分布式并行状态管理：`GroupCoordinator`
- Triton-Ascend运行时：`triton.jit`、`tl`

### 2.2 内部适配模块

适配Triton-Ascend接口和Python封装层调用方式。

### 2.3 需求模块设计

#### 2.3.1 算子原型

本算子采用Triton-Ascend实现，以下原型描述的是Triton kernel与Python封装层的逻辑接口。

1. 输入/输出定义

| 名称 | 类别 | dtype | format | shape | 介绍 |
| --- | --- | --- | --- | --- | --- |
| `outputs` | 输入 | fp16/fp32/bf16 | ND | `[B, H, D]` | 各rank局部注意力输出 |
| `lses` | 输入 | fp32 | ND | `[N, B, H]` | 各rank的局部log-sum-exp |
| `new_output` | 输出 | fp16/fp32/bf16 | ND | `[B, H, D]` | 校正后的注意力输出 |
| `vlse` | 输出 | fp32 | ND | `[B, H]` | 全局log-sum-exp |
| `outputs_stride_B` | 输入 | int64 | 标量 | - | outputs batch维度stride |
| `outputs_stride_H` | 输入 | int64 | 标量 | - | outputs head维度stride |
| `outputs_stride_D` | 输入 | int64 | 标量 | - | outputs dimension维度stride |
| `lses_stride_N` | 输入 | int64 | 标量 | - | lses rank维度stride |
| `lses_stride_B` | 输入 | int64 | 标量 | - | lses batch维度stride |
| `lses_stride_H` | 输入 | int64 | 标量 | - | lses head维度stride |
| `lse_idx` | 输入 | int32 | 标量 | - | 当前rank在CP group中的索引 |
| `HEAD_DIM` | 属性 | int | - | - | 注意力头维度（编译期常量） |
| `N_ROUNDED` | 属性 | int | - | - | 向上对齐到Triton tile大小的rank数（编译期常量） |
| `IS_BASE_E` | 属性 | bool | - | - | 是否使用自然指数（编译期常量） |

2. 输入输出语义

- `outputs[batch, head, dim]` 存储第`batch`个batch、第`head`个head的局部注意力输出向量；
- `lses[rank, batch, head]` 存储第`rank`个rank、第`batch`个batch、第`head`个head的局部log-sum-exp值；
- `new_output[batch, head, dim]` 存储校正后的注意力输出向量；
- `vlse[batch, head]` 存储全局log-sum-exp值；
- `lse_idx`指定当前rank的索引，用于从lses中取出当前rank的局部LSE值计算缩放因子；
- 当`lse`包含NaN或Inf时，会被清洗为`-inf`；
- 当所有lse都是`-inf`时（空序列），`lse_max`被置为0，全局LSE计算结果为`-inf`（表示空序列）；
- 缩放因子计算时会进行相同的NaN和Inf清洗处理。

#### 2.3.2 算子约束

支持Atlas A2/A3训练系列产品，支持Triton-Ascend已支持的数据类型。

## 三、需求详细设计

### 3.1 使能方式

- 当前调用框架：
  - PyTorch + Triton-Ascend JIT
- 接口接入方式：
  - 在Python封装函数中根据输入tensor、shape和dtype计算grid与编译期常量，再调用Triton kernel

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

本算子按Vector算子设计，核心计算为基于LSE的注意力输出重缩放（含`tl.max`、`tl.sum`、`tl.exp`/`tl.exp2`、`tl.log`/`tl.log2`等向量操作），不含`tl.dot`矩阵乘法，因此使用Vector Core执行。

Host侧分核采用2D Grid组织方式：`grid = (B, H, 1)`，每个program处理一个(batch, head)对的LSE校正。这种组织方式与vLLM社区Triton参考实现一致，保证了每个program的计算量均衡。

##### 3.2.1.2 数据分块与内存优化策略

数据分块以连续访存为原则。输入`outputs`为`[B, H, D]`的3D张量，`lses`为`[N, B, H]`的3D张量。kernel内部以`HEAD_DIM`作为d_offsets步长，以`N_ROUNDED`作为num_n_offsets步长进行向量化加载。

UB空间估算（典型场景`B=4, H=8, D=128, N=2, dtype=fp16`）：
- `lse`向量：N_ROUNDED * 4B(fp32) = 约256B（假设N_ROUNDED=64）
- `lse_exp`向量：N_ROUNDED * 4B(fp32) = 约256B
- `output`向量：HEAD_DIM * 2B(fp16) = 256B，加载后可能需要fp32中间结果
- 中间结果（重缩放结果等）：约512B
- 总计约1-2KB，远小于192KB UB限制

##### 3.2.1.3 Host侧路径选择策略

当前实现为单一路径，不存在路径选择问题。

#### 3.2.2 Kernel侧设计

##### 3.2.2.1 Kernel实现描述

Kernel侧采用一次性加载所有rank的LSE数据进行校正处理，每个program固定负责一个(batch, head)对，整体执行逻辑如下：

```python
batch_idx = tl.program_id(axis=0).to(tl.int64)
head_idx = tl.program_id(axis=1).to(tl.int64)
d_offsets = tl.arange(0, HEAD_DIM)
num_n_offsets = tl.arange(0, N_ROUNDED)

# 1. 加载所有rank的LSE并计算全局LSE
lse_offsets = num_n_offsets * lses_stride_N + batch_idx * lses_stride_B + head_idx * lses_stride_H
lse = tl.load(lses_ptr + lse_offsets)

# 2. NaN和Inf清洗
lse = tl.where((lse != lse) | (lse == float("inf")), -float("inf"), lse)

# 3. 计算lse_max并处理全-inf情况
lse_max = tl.max(lse, axis=0)
lse_max = tl.where(lse_max == -float("inf"), 0, lse_max)

# 4. 重缩放并计算全局LSE
lse = lse - lse_max
if IS_BASE_E:
    lse_exp = tl.exp(lse)
    lse_acc = tl.sum(lse_exp, axis=0)
    lse = tl.log(lse_acc)
else:
    lse_exp = tl.exp2(lse)
    lse_acc = tl.sum(lse_exp, axis=0)
    lse = tl.log2(lse_acc)
lse = lse + lse_max

# 5. 存储全局LSE到vlse_ptr
lse_offsets = batch_idx * lses_stride_B + head_idx * lses_stride_H
tl.store(vlse_ptr + lse_offsets, lse)

# 6. 计算output偏移量
output_offsets = batch_idx * outputs_stride_B + head_idx * outputs_stride_H + d_offsets * outputs_stride_D

# 7. 加载当前rank的局部LSE，计算缩放因子
lse_offset = lse_idx * lses_stride_N + batch_idx * lses_stride_B + head_idx * lses_stride_H
lse_tmp = tl.load(lses_ptr + lse_offset)
lse_finally = lse_tmp - lse

# 8. 缩放因子NaN和Inf清洗
lse_finally = tl.where((lse_finally != lse_finally) | (lse_finally == float("inf")), -float("inf"), lse_finally)

# 9. 计算缩放因子并校正输出
factor = tl.exp(lse_finally) if IS_BASE_E else tl.exp2(lse_finally)
output = tl.load(outputs_ptr + output_offsets)
output = output * factor

# 10. 存储校正后的输出
tl.store(new_output_ptr + output_offsets, output)
```

关键实现细节：

1. **NaN和Inf清洗**：使用`tl.where((lse != lse) | (lse == float("inf")), -float("inf"), lse)`将NaN和正Inf清洗为负Inf。`lse != lse`用于检测NaN（因为NaN不等于自身）。

2. **全-inf处理**：当所有lse值都是`-inf`时（空序列场景），`tl.max`返回`-inf`，此时将`lse_max`置为0以避免后续计算出现问题。

3. **精度处理**：LSE计算使用fp32（`tl.exp`、`tl.log`等操作默认使用fp32），保证Online Softmax中间计算精度。注意力输出使用输入数据类型（fp16/bf16/fp32），由Triton自动处理类型转换。

4. **指数底选择**：通过`IS_BASE_E`编译期常量选择使用自然指数`exp`还是底数为2的指数`exp2`，适用于不同的数值稳定性需求。

5. **缩放因子计算**：当前rank的缩放因子为`exp(lse_tmp - lse_final)`，其中`lse_tmp`是当前rank的局部LSE，`lse_final`是全局LSE。

6. **输出偏移量计算**：使用strides显式计算输出偏移量，支持非连续内存布局。

##### 3.2.2.2 Kernel实现流程图

![mermaid-diagram-2026-04-22-221707.png](https://raw.gitcode.com/user-images/assets/8499256/518424af-8f6c-439c-856c-5d43fdea3936/mermaid-diagram-2026-04-22-221707.png 'mermaid-diagram-2026-04-22-221707.png')


##### 3.2.2.3 与vLLM社区Triton参考实现差异分析

vLLM社区Triton参考实现采用如下grid组织方式：

```text
grid = (B, H, 1)
```

两者的主要差异如下：

- vLLM社区Triton参考实现中，`lse`加载后未显式进行NaN清洗；
- 当前设计中，对LSE值进行了显式的NaN和Inf清洗：`lse = tl.where((lse != lse) | (lse == float("inf")), -float("inf"), lse)`，满足Ascend对数值安全的严格要求；
- vLLM社区Triton参考实现中，`lse_finally`的计算未携带mask参数；
- 当前设计中，`lse_finally`同样进行了NaN和Inf清洗处理；
- 两者在数值处理上的差异体现了Ascend平台对安全性和数值稳定性的额外关注。

上述差异不改变算子的语义和结果定义，主要体现在Ascend安全约束的适配上。当前设计面向Ascend Vector场景，对数值处理进行了加强，以保证在昇腾NPU上的数值稳定性。

### 3.3 支持硬件

Atlas A2/A3训练系列产品

### 3.4 算子约束限制

| 约束项 | 约束内容 | 说明 |
|--------|----------|------|
| HEAD_DIM | 编译期常量（tl.constexpr） | Triton编译期需确定头维度以生成静态IR |
| N_ROUNDED | 编译期常量（tl.constexpr） | 向上对齐的rank数量，用于向量化加载 |
| IS_BASE_E | 编译期常量（tl.constexpr） | 选择exp或exp2 |
| 数据类型 | fp16/fp32/bf16 | outputs/new_output的数据类型 |
| lses/vlse | fp32 | LSE计算需fp32精度保证 |
| Grid维度 | 各轴 <= 65535 | NPU硬件限制 |
| B (batch size) | >= 1 | 至少包含一个batch |
| H (num heads) | >= 1 | 至少包含一个attention head |
| N (cp world_size) | >= 1 | 至少包含一个rank |
| 输入tensor | 需为连续内存 | 保证访存效率 |

## 四、特性交叉分析

本算子用于Context-Parallel分布式注意力计算的输出校正阶段，与前置的分布式注意力计算模块（各rank独立计算局部注意力）和后续的跨rank All-Reduce归约模块直接相关。

`lses`数据由前置分布式注意力计算模块产生，其数据组织和数值范围需要与前置模块保持一致。`new_output`和`vlse`数据供给后续All-Reduce归约模块使用，其数据组织需要与后续模块保持一致。

`IS_BASE_E`参数影响指数底的选择，需与前置注意力计算模块的LSE计算保持一致（例如，如果前置模块使用exp2，则此处也应使用exp2）。

## 五、可维可测分析

### 5.1 精度标准 / 性能标准

| 验收项 | 描述 | 标准来源 |
| --- | --- | --- |
| 精度标准 | 与PyTorch参考实现比对通过，fp16: atol=1e-3/rtol=1e-3，bf16: atol=1e-2/rtol=1e-2，fp32: atol=1e-5/rtol=1e-5 | 任务书与验收脚本 |
| 功能标准 | 与vLLM社区Triton参考实现核心语义一致，支持任务脚本输入场景 | 任务书 |

功能精度以任务书及验收脚本要求为准

### 5.2 兼容性分析

本算子与昇腾NPU上的Triton-Ascend运行时兼容，支持Atlas A2/A3训练系列产品。Python封装层提供与vLLM社区一致的接口，易于集成到现有的分布式训练框架中。
