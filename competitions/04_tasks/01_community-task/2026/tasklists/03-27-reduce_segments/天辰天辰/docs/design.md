# reduce_segments算子设计文档

---

## 一、需求背景

### 1.1 需求来源

通过社区任务完成开源仓算子贡献的需求。

### 1.2 背景介绍

#### 1.2.1 reduce_segments算子实现优化

`reduce_segments` 的设计以任务书要求和 vLLM 社区 Triton 参考实现为依据，目标是在昇腾 NPU 上完成语义一致、精度达标、性能满足验收要求的 Triton-Ascend 版本。

主要参考文件如下：

- 任务说明文档：reduce_segments算子开发任务书
- vLLM 社区 Triton 参考实现：[triton_unified_attention.py](https://github.com/vllm-project/vllm/blob/main/vllm/v1/attention/ops/triton_unified_attention.py)

本算子用于将分段（segment）计算的注意力输出进行归约合并，得到最终的注意力输出结果。在分段注意力计算中，KV序列被划分为多个段，每段独立计算注意力并产生局部结果（包括局部最大值、局部指数和、局部加权输出）。`reduce_segments` 算子负责将这些分段结果合并为全局一致的输出，其数学本质是 **Online Softmax 的跨段归约**。

#### 1.2.2 reduce_segments算子现状分析

##### 1.2.2.1 vLLM 社区 Triton 参考实现支持的数据布局与输入输出语义

- 输入 `segm_output` 逻辑形状：
  - `[num_tokens, num_query_heads, max_num_segments, head_size_padded]`
- 输入 `segm_max` 逻辑形状：
  - `[num_tokens, num_query_heads, max_num_segments]`，dtype 为 `fp32`
- 输入 `segm_expsum` 逻辑形状：
  - `[num_tokens, num_query_heads, max_num_segments]`，dtype 为 `fp32`
- 输出 `output` 逻辑形状：
  - `[num_tokens, num_query_heads, head_size]`
- `seq_lens` 逻辑形状：
  - `[num_seqs]`，dtype 为 `int32`
- `query_start_len` 逻辑形状：
  - `[num_seqs+1]`，dtype 为 `int32`，为各序列 query token 起始位置的前缀和
- `slot_mapping[token] < 0` 表示 padding token，需要跳过写入
- KV cache dtype：
  - vLLM 社区 Triton 参考实现支持 `auto` 和 FP8 量化输出场景；
  - 需要覆盖验收测试中的 dtype 与输入场景；
  - 已提供样例为 `fp16`、`NUM_SEGMENTS_PER_SEQ=4`、`USE_FP8=False`

从当前输入场景可以看出，非 FP8 输出、`segm_max`/`segm_expsum` 为 fp32 是主要处理场景，`segm_output` 采用标准的 `[num_tokens, num_query_heads, max_num_segments, head_size_padded]` 组织方式。这类场景下算子的主要开销来自段数据的加载与 Online Softmax 归约计算，属于访存密集型算子。

##### 1.2.2.2 数学原理

分段注意力计算中，每个段 $s$ 独立维护：
- 局部最大值：$m_s = \max_{i \in \text{seg}_s}(q \cdot k_i)$
- 局部指数和：$l_s = \sum_{i \in \text{seg}_s} e^{q \cdot k_i - m_s}$
- 局部加权输出：$o_s = \sum_{i \in \text{seg}_s} e^{q \cdot k_i - m_s} \cdot v_i$

合并时需要计算全局最大值并对各段结果进行重缩放：
1. 全局最大值：$m_{global} = \max_s(m_s)$
2. 重缩放指数和：$l'_s = l_s \cdot e^{m_s - m_{global}}$
3. 全局指数和：$L = \sum_s l'_s$
4. 重缩放输出：$o'_s = o_s \cdot e^{m_s - m_{global}}$
5. 最终输出：$O = \frac{\sum_s o'_s}{L}$

当 $L = 0$ 时（空序列），输出为 0。

##### 1.2.2.3 vLLM 社区 Triton 参考实现分析

vLLM 社区 Triton 参考实现的主逻辑如下：

1. 以 `program_id(axis=0)` 对应 query_token，以 `program_id(axis=1)` 对应 query_head；
2. 通过 `find_seq_idx` 二分查找确定当前 query token 所属序列索引 `seq_idx`；
3. 加载 `seq_lens[seq_idx]`，计算有效段数 `act_num_segments` 及对应 mask；
4. 一次性加载所有段的 `segm_max`，计算 `overall_max = max(segm_max)`；
5. 加载所有段的 `segm_expsum`，执行重缩放 `segm_expsum *= exp(segm_max - overall_max)`，求和得到 `overall_expsum`；
6. 加载所有段的 `segm_output`，执行重缩放 `segm_output *= exp(segm_max - overall_max)[:, None]`，沿段维度求和得到 `acc_sum`；
7. 安全覆盖除法 `acc = where(overall_expsum == 0, 0, acc_sum / overall_expsum)`；
8. 若 `USE_FP8=True`，执行缩放和截断后写入输出；否则直接写入。

该实现的优点是逻辑直接、与 GPU 上大规模并行模型匹配良好；缺点是在昇腾 NPU 上存在两个问题：

- 一次性加载所有段数据（`segm_max[NUM_SEGMENTS_PER_SEQ]`、`segm_expsum[NUM_SEGMENTS_PER_SEQ]`、`segm_output[NUM_SEGMENTS_PER_SEQ, HEAD_SIZE_PADDED]`），当 `NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED` 较大时可能导致 UB 溢出（910B UB 为 192KB）；
- Grid 维度 `(num_query_tokens, num_query_heads)` 直接与 token 数和 head 数相关，当 `num_query_tokens > 65535` 时会触发 NPU grid 维度限制。

##### 1.2.2.4 vLLM 社区 Triton 参考实现流程图

```mermaid
flowchart TD
    A([开始]) --> B[读取 query_token_idx 和 query_head_idx]
    B --> C[通过 find_seq_idx 二分查找确定 seq_idx]
    C --> D[加载 seq_lens 获得 seq_len]
    D --> E[计算 act_num_segments 和 segm_mask/dim_mask]
    E --> F[加载 segm_max 并计算 overall_max]
    F --> G[加载 segm_expsum 并重缩放]
    G --> H[计算 overall_expsum = sum 重缩放后的 segm_expsum]
    H --> I[加载 segm_output 并重缩放]
    I --> J[计算 acc_sum = sum 重缩放后的 segm_output axis=0]
    J --> K[安全除法 acc = acc_sum / overall_expsum]
    K --> L{USE_FP8?}
    L -->|是| M[按 out_scale_inv 缩放并 clamp]
    L -->|否| N[直接输出]
    M --> O[写入 output_ptr]
    N --> O
    O --> P([结束])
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
| `output` | 输出 | fp16/fp32/bf16 | ND | `[num_tokens, num_query_heads, head_size]` | 最终注意力输出 |
| `segm_output` | 输入 | fp16/fp32/bf16 | ND | `[num_tokens, num_query_heads, max_num_segments, head_size_padded]` | 各段注意力加权输出 |
| `segm_max` | 输入 | fp32 | ND | `[num_tokens, num_query_heads, max_num_segments]` | 各段注意力最大值 |
| `segm_expsum` | 输入 | fp32 | ND | `[num_tokens, num_query_heads, max_num_segments]` | 各段注意力指数和 |
| `seq_lens` | 输入 | int32 | ND | `[num_seqs]` | 各序列的实际长度 |
| `query_start_len` | 输入 | int32 | ND | `[num_seqs+1]` | 各序列 query token 起始位置前缀和 |
| `out_scale_inv` | 输入 | fp32 | ND/标量 | `[1]` 或标量 | FP8 输出缩放因子倒数（仅 USE_FP8=True 时使用） |
| `num_seqs` | 属性 | int | - | - | 批次中序列数量 |
| `num_query_heads` | 属性 | int | - | - | query 头数 |
| `TILE_SIZE` | 属性 | int | - | - | KV 分块大小 |
| `HEAD_SIZE` | 属性 | int | - | - | 注意力头维度（必须为 2 的幂） |
| `HEAD_SIZE_PADDED` | 属性 | int | - | - | 对齐到 2 的幂的头维度 |
| `BLOCK_Q` | 属性 | int | - | - | query 分块大小（1 为解码模式） |
| `NUM_SEGMENTS_PER_SEQ` | 属性 | int | - | - | 每序列最大段数 |
| `USE_FP8` | 属性 | bool | - | - | 是否启用 FP8 量化输出 |

2. 输入输出语义

- `segm_output[token, head, seg, :]` 存储第 `token` 个 query token、第 `head` 个 head、第 `seg` 个段的注意力加权输出；
- `segm_max[token, head, seg]` 和 `segm_expsum[token, head, seg]` 分别存储对应段的最大值和指数和；
- 有效段数 `act_num_segments` 由 `seq_len`、`NUM_SEGMENTS_PER_SEQ`、`TILE_SIZE` 联合计算：`tiles_per_segment = ceil(seq_len / (NUM_SEGMENTS_PER_SEQ * TILE_SIZE))`，`act_num_segments = ceil(seq_len / (tiles_per_segment * TILE_SIZE))`；
- 超出 `act_num_segments` 的段通过 mask 屏蔽，不参与归约计算；
- 当 `overall_expsum == 0` 时（空序列），输出为 0；
- 当 `USE_FP8=True` 时，输出需按 `out_scale_inv` 缩放并 clamp 到 FP8 范围 `[-448, 448]`。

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

本算子按 Vector 算子设计，核心计算为 Online Softmax 跨段归约（含 `tl.max`、`tl.sum`、`tl.exp` 等向量操作），不含 `tl.dot` 矩阵乘法，因此使用 Vector Core 执行。

Host 侧分核采用 2D Grid 组织方式：`grid = (num_query_tokens, num_query_heads)`，每个 program 处理一个 (query_token, query_head) 对的所有段归约。这种组织方式与 vLLM 社区 Triton 参考实现一致，保证了每个 program 的计算量均衡，且无需核内循环分发。

当 `num_query_tokens > 65535` 时，需对 token 维度进行分块处理，引入外层 Host 侧循环分批调用 kernel，每批处理不超过 65535 个 token。

##### 3.2.1.2 数据分块与内存优化策略

数据分块以 UB 安全和连续访存为原则。整体上以 `NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED` 较小的场景（如 `NUM_SEGMENTS_PER_SEQ=4, HEAD_SIZE_PADDED=128`）作为主要优化场景，采用一次性加载所有段数据的方式。

UB 空间估算（主要场景 `NUM_SEGMENTS_PER_SEQ=4, HEAD_SIZE_PADDED=128, dtype=fp16`）：
- `segm_max`: 4 * 4B(fp32) = 16B
- `segm_expsum`: 4 * 4B(fp32) = 16B
- `segm_output`: 4 * 128 * 2B(fp16) = 1024B，加载后转 fp32: 4 * 128 * 4B = 2048B
- 中间结果（exp 值、重缩放结果等）: 约 2048B
- 总计约 5KB，远小于 192KB UB 限制

当 `NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED` 较大导致 UB 溢出时，采用分段循环加载策略：将 `NUM_SEGMENTS_PER_SEQ` 拆分为多个 chunk，每个 chunk 大小为 `SEG_CHUNK_SIZE`，循环加载并使用 running Online Softmax 累加归约结果。`SEG_CHUNK_SIZE` 根据 UB 容量动态计算：`SEG_CHUNK_SIZE = UB_SIZE // (HEAD_SIZE_PADDED * sizeof(fp32) + 2 * sizeof(fp32))`。

##### 3.2.1.3 Host侧路径选择策略

Host 侧根据 `NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED * sizeof(fp32)` 与 UB 容量的关系选择不同实现路径：

- 当数据量在 UB 容量范围内时，使用一次性加载路径（主路径），与 vLLM 社区 Triton 参考实现逻辑一致；
- 当数据量超出 UB 容量时，使用分段循环加载路径，在 kernel 内按 chunk 循环加载段数据并维护 running Online Softmax 状态。

当前实现以主路径为主，分段循环路径作为后续优化方向。

#### 3.2.2 Kernel侧设计

##### 3.2.2.1 Kernel实现描述

Kernel 侧采用一次性加载所有段数据的处理路径，每个 program 固定负责一个 (query_token, query_head) 对，整体执行逻辑如下：

```python
query_token_idx = tl.program_id(0)
query_head_idx = tl.program_id(1)

# 1. 二分查找确定序列索引
is_decoding = (BLOCK_Q == 1)
if is_decoding:
    seq_idx = query_token_idx % num_seqs
else:
    # 在 query_start_len 上二分查找
    seq_idx = binary_search(query_start_len_ptr, query_token_idx, num_seqs)

# 2. 加载序列长度，计算有效段数和 mask
seq_len = tl.load(seq_lens_ptr + seq_idx)
tiles_per_segment = cdiv(seq_len, NUM_SEGMENTS_PER_SEQ * TILE_SIZE)
act_num_segments = cdiv(seq_len, tiles_per_segment * TILE_SIZE)
segm_mask = tl.arange(0, NUM_SEGMENTS_PER_SEQ) < act_num_segments
dim_mask = tl.arange(0, HEAD_SIZE_PADDED) < HEAD_SIZE

# 3. 加载段最大值，计算全局最大值
segm_max = tl.load(segm_max_ptr + offset, mask=segm_mask, other=-inf)
overall_max = tl.max(segm_max)

# 4. 加载段指数和，重缩放并求和
segm_expsum = tl.load(segm_expsum_ptr + offset, mask=segm_mask, other=0.0)
segm_expsum = segm_expsum * tl.exp(segm_max - overall_max)
overall_expsum = tl.sum(segm_expsum)

# 5. 加载段输出，转 fp32，重缩放并归约
segm_output = tl.load(segm_output_ptr + offset_2d,
                       mask=segm_mask[:, None] & dim_mask[None, :],
                       other=0.0).to(tl.float32)
segm_output = segm_output * tl.exp(segm_max - overall_max)[:, None]
acc_sum = tl.sum(segm_output, axis=0)

# 6. 安全覆盖除法
acc = tl.where(overall_expsum == 0.0, 0.0, acc_sum / overall_expsum)

# 7. 可选 FP8 量化
if USE_FP8:
    acc = acc * tl.load(out_scale_inv)
    acc = tl.clamp(acc, FP8_MIN, FP8_MAX)

# 8. 写回结果
tl.store(output_ptr + output_offset, acc, mask=dim_mask)
```

关键实现细节：

1. **二分查找 `_find_seq_idx`**：在 `query_start_len_ptr` 上执行二分查找，查找范围为 `[0, num_seqs)`，循环上限为 32 次（覆盖 `num_seqs <= 2^32`）。解码模式下直接取模 `query_token_idx % num_seqs`。

2. **精度处理**：`segm_max` 和 `segm_expsum` 本身为 fp32，保证 Online Softmax 中间计算精度。`segm_output` 加载后显式转为 fp32（`.to(tl.float32)`）进行重缩放和归约，最终结果由 Triton 自动转回输出指针的数据类型。

3. **Mask 处理**：所有 `tl.load`/`tl.store` 均携带 mask 参数，满足 Ascend 对越界访问零容错的要求。`segm_mask` 屏蔽无效段，`dim_mask` 屏蔽 HEAD_SIZE_PADDED 中超出 HEAD_SIZE 的部分。

4. **安全除法**：使用 `tl.where(overall_expsum == 0.0, 0.0, acc_sum / overall_expsum)` 避免空序列时的零除问题。

##### 3.2.2.2 Kernel实现流程图

```mermaid
flowchart TD
    A([开始]) --> B[读取 query_token_idx 和 query_head_idx]
    B --> C{is_decoding?}
    C -->|是| D[seq_idx = query_token_idx % num_seqs]
    C -->|否| E[在 query_start_len 上二分查找 seq_idx]
    D --> F[加载 seq_lens 获得 seq_len]
    E --> F
    F --> G[计算 tiles_per_segment 和 act_num_segments]
    G --> H[构造 segm_mask 和 dim_mask]
    H --> I[加载 segm_max mask=segm_mask other=-inf]
    I --> J[计算 overall_max = max segm_max]
    J --> K[加载 segm_expsum mask=segm_mask other=0.0]
    K --> L[重缩放 segm_expsum *= exp segm_max - overall_max]
    L --> M[计算 overall_expsum = sum segm_expsum]
    M --> N[加载 segm_output 并转 fp32 mask=segm_mask & dim_mask]
    N --> O[重缩放 segm_output *= exp segm_max - overall_max]
    O --> P[计算 acc_sum = sum segm_output axis=0]
    P --> Q{overall_expsum == 0?}
    Q -->|是| R[acc = 0]
    Q -->|否| S[acc = acc_sum / overall_expsum]
    R --> T{USE_FP8?}
    S --> T
    T -->|是| U[acc *= out_scale_inv 并 clamp FP8_MIN FP8_MAX]
    T -->|否| V[写入 output_ptr mask=dim_mask]
    U --> V
    V --> W([结束])
```

##### 3.2.2.3 与 vLLM 社区 Triton 参考实现差异分析

vLLM 社区 Triton 参考实现采用如下 grid 组织方式：

```text
grid = (num_query_tokens, num_query_heads)
```

两者的主要差异如下：

- vLLM 社区 Triton 参考实现中，`segm_output` 加载后未显式转为 fp32，依赖 Triton 自动类型提升；
- 当前设计中，`segm_output` 加载后显式调用 `.to(tl.float32)` 转为 fp32 再进行归约计算，保证 Ascend Vector Core 上的归约精度；
- vLLM 社区 Triton 参考实现中，`_find_seq_idx` 内的 `tl.load` 未携带 mask 参数；
- 当前设计中，`_find_seq_idx` 内的 `tl.load` 添加了 `mask=mid < num_seqs` 参数，满足 Ascend 对越界访问零容错的要求。

上述差异不改变算子的语义和结果定义，主要体现在精度保障和 Ascend 安全约束的适配上。当前设计面向 Ascend Vector 场景，对精度处理和 mask 完整性进行了加强，以保证在昇腾 NPU 上的正确性和数值稳定性。

### 3.3 支持硬件

Atlas A2/A3 训练系列产品

### 3.4 算子约束限制

| 约束项 | 约束内容 | 说明 |
|--------|----------|------|
| HEAD_SIZE | 必须为 2 的幂 | Triton kernel 中 `tl.arange` 对齐要求 |
| HEAD_SIZE_PADDED | 必须为 2 的幂，且 >= HEAD_SIZE | 用于 mask 处理非对齐头维度 |
| NUM_SEGMENTS_PER_SEQ | 编译期常量（tl.constexpr） | Triton 编译期需确定段数以生成静态 IR |
| TILE_SIZE | 编译期常量（tl.constexpr） | KV 分块大小 |
| BLOCK_Q | 编译期常量（tl.constexpr） | query 分块大小 |
| USE_FP8 | 编译期常量（tl.constexpr） | FP8 量化开关 |
| 数据类型 | fp16/fp32/bf16 | Triton-Ascend 已支持的数据类型 |
| segm_max/segm_expsum | fp32 | Online Softmax 中间结果需 fp32 精度 |
| UB 空间 | NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED * sizeof(fp32) + NUM_SEGMENTS_PER_SEQ * 2 * sizeof(fp32) <= UB_SIZE | 避免一次性加载超出 UB 容量 |
| Grid 维度 | 各轴 <= 65535 | NPU 硬件限制 |
| num_seqs | >= 1 | 至少包含一个序列 |
| seq_lens | 各元素 > 0 | 序列长度必须为正 |
| 输入 tensor | 需为连续内存 | 保证访存效率 |

## 四、特性交叉分析

本算子用于将分段注意力计算的局部结果合并为全局输出，与前置的段注意力计算模块（segment attention kernel）和后续的输出处理模块直接相关。`segm_max`、`segm_expsum`、`segm_output` 的数据组织和语义需要与前置段注意力计算模块保持一致，`output` 的数据组织需要与后续模块保持一致，否则会影响最终计算结果。

FP8 量化输出路径与非 FP8 路径在输出数据类型上存在差异：FP8 路径下输出为 fp8e4m3fn 范围内的值，非 FP8 路径下输出与 `segm_output` 数据类型一致。两条路径在 `overall_expsum == 0` 时的行为一致，均输出 0。

## 五、可维可测分析

### 5.1 精度标准 / 性能标准

| 验收项 | 描述 | 标准来源 |
| --- | --- | --- |
| 精度标准 | 与 PyTorch 参考实现比对通过，fp16: atol=1e-3/rtol=1e-3，bf16: atol=1e-2/rtol=1e-2，fp32: atol=1e-5/rtol=1e-5 | 任务书与验收脚本 |
| 性能标准 | 任务书要求达到 `11.664 us` | 任务书 |
| 功能标准 | 与vLLM 社区 Triton 参考实现核心语义一致，支持任务脚本输入场景 | 任务书 |

功能、精度和性能以任务书及验收脚本要求为准，正式性能结论以 `msprof` / `msprof op` 结果为准。

**精度比对方法**：

1. 构造 PyTorch 参考实现：使用小算子拼接方式实现分段注意力归约（加载各段 max/expsum/output，执行 Online Softmax 合并逻辑）
2. 对 Triton kernel 输出与 PyTorch 参考实现输出进行逐元素比对
3. 使用 `torch.testing.assert_close(triton_output, torch_output, atol=atol, rtol=rtol)` 验证

**精度测试用例设计**：

| 用例编号 | 数据类型 | num_seqs | num_query_heads | head_size | NUM_SEGMENTS_PER_SEQ | seq_lens | USE_FP8 | 说明 |
|----------|----------|----------|-----------------|-----------|---------------------|----------|---------|------|
| 1 | fp16 | 1 | 8 | 128 | 4 | [128] | False | 单序列基本场景 |
| 2 | fp16 | 4 | 8 | 128 | 4 | [32, 64, 128, 256] | False | 多序列变长场景 |
| 3 | fp16 | 4 | 8 | 64 | 2 | [16, 32, 64, 128] | False | 小头维度场景 |
| 4 | fp32 | 2 | 4 | 128 | 4 | [64, 128] | False | fp32 精度场景 |
| 5 | bf16 | 2 | 8 | 128 | 4 | [64, 128] | False | bf16 精度场景 |
| 6 | fp16 | 4 | 8 | 128 | 4 | [32, 64, 128, 256] | True | FP8 量化输出场景 |
| 7 | fp16 | 1 | 8 | 256 | 8 | [512] | False | 大头维度多段场景 |
| 8 | fp16 | 8 | 16 | 128 | 4 | [16]*8 | False | 多序列等长场景 |

**性能测试用例设计**：

| 用例编号 | 数据类型 | num_seqs | num_query_heads | head_size | NUM_SEGMENTS_PER_SEQ | seq_lens | 说明 |
|----------|----------|----------|-----------------|-----------|---------------------|----------|------|
| 1 | fp16 | 4 | 8 | 128 | 4 | [32, 64, 128, 256] | 典型推理场景 |
| 2 | fp16 | 1 | 8 | 128 | 4 | [256] | 单序列长文本场景 |
| 3 | bf16 | 4 | 8 | 128 | 4 | [32, 64, 128, 256] | bf16 推理场景 |

### 5.2 兼容性分析

支持任务要求的 shape、dtype 和 NUM_SEGMENTS_PER_SEQ 场景，面向 Atlas A2/A3 训练系列产品设计。算子通过 mask 处理非对齐维度（HEAD_SIZE_PADDED > HEAD_SIZE）和无效段（act_num_segments < NUM_SEGMENTS_PER_SEQ），并根据 USE_FP8 选择对应处理路径。
