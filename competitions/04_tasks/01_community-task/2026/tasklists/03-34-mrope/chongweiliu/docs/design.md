# MRoPE 算子设计文档

# 需求背景

## 需求来源

本算子来自解码推理场景，目标是在 Atlas A2 推理系列产品上使用 Triton-Ascend 实现与 `torch_npu.npu_mrope` 核心语义一致的 RoPE/MRoPE 算子。

参考接口：`torch_npu.npu_mrope`。

## 背景介绍

RoPE 通过预计算的 cos/sin cache 对 query/key 的 rotary 维度施加旋转位置编码。MRoPE 在 RoPE 基础上把 half rotary 维度拆成多个 section，不同 section 使用 positions 的不同行作为位置索引。

任务书原型中 `query/key` 为二维张量：

```text
query: [num_tokens, num_q_heads * head_size]
key:   [num_tokens, num_k_heads * head_size]
```

本实现按该原型实现，不额外扩大为 3D 输入或其他 dtype。

# 需求分析

## 需求描述

实现 `mrope(positions, query, key, cos_sin_cache, head_size=128, mrope_section=None, rotary_mode="half", cache_mode="default") -> (query_out, key_out)`。

## 需求拆解

1. 支持 RoPE 模式：`mrope_section` 不传或为 `[0,0,0]`，`positions` shape 为 `[num_tokens]`。
2. 支持 MRoPE 模式：`mrope_section` 长度为 3 或 4，`positions` shape 为 `[section_len, num_tokens]`。
3. 支持 `rotary_mode="half"` 和 `"interleave"`。
4. 支持 `cache_mode="default"` 和 `"interleave"`，其中 `[16,16,16,16]` section 仅支持 default cache。
5. 输入 dtype 按任务书为 `bfloat16`，positions 为 `int64`。
6. 针对主流 `head_size=128`、`rotary_dim=128/64` 和 section 组合使用专门 pair kernel，否则走通用 apply kernel。

# 详细设计

## 算子分析

### 算子原型

```python
def mrope(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    head_size: int = 128,
    mrope_section=None,
    rotary_mode: str = "half",
    cache_mode: str = "default",
) -> tuple[torch.Tensor, torch.Tensor]
```

| 参数 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 | shape |
| --- | --- | --- | --- | --- | --- |
| positions | 输入 | 位置索引 | int64 | ND | RoPE: `[T]`; MRoPE: `[3,T]` 或 `[4,T]` |
| query | 输入 | Query | bfloat16 | ND | `[T, num_q_heads * head_size]` |
| key | 输入 | Key | bfloat16 | ND | `[T, num_k_heads * head_size]` |
| cos_sin_cache | 输入 | 预计算 cos/sin cache | bfloat16 | ND | `[max_seq_len, rotary_dim]` |
| head_size | 属性 | 单头维度 | int64 | - | 标量 |
| mrope_section | 属性 | MRoPE 分段配置 | int64 list | - | 长度 3 或 4 |
| rotary_mode | 属性 | half 或 interleave | string | - | 标量 |
| cache_mode | 属性 | default 或 interleave | string | - | 标量 |
| query_out | 输出 | 旋转后的 Query | bfloat16 | ND | 同 query |
| key_out | 输出 | 旋转后的 Key | bfloat16 | ND | 同 key |

### 数学公式

RoPE 模式下，对每个 token 使用同一行 positions：

```text
pos = positions[t]
cos, sin = cos_sin_cache[pos]
```

MRoPE 模式下，根据 `mrope_section` 将 half rotary 维度拆段，每段使用 positions 的不同行：

```text
section = [s0, s1, s2] or [s0, s1, s2, s3]
sum(section) = rotary_dim / 2
```

`rotary_mode="half"` 时使用 NeoX 风格：

```text
first  = x[..., :rotary_dim/2]
second = x[..., rotary_dim/2:rotary_dim]
out_first  = first * cos - second * sin
out_second = second * cos + first * sin
```

`rotary_mode="interleave"` 时使用 GPT-J 风格，以偶/奇维为一组旋转。

### 支持数据类型

任务书要求 `query/key/cos_sin_cache` 为 `bfloat16`，positions 为 `int64`。kernel 内部将参与旋转的值转为 `float32` 计算，输出写回 `bfloat16`。

### 支持形状

当前实现遵循任务书二维原型，不额外声明 3D 输入支持：

```text
query/key: [num_tokens, num_heads * head_size]
```

`query` 与 `key` 的 token 数必须相同，head 数可以不同。

## 算子实现

### Host 侧设计

入口校验拆成三类 helper，避免把所有判断堆在 `mrope` 主函数里：

1. `_check_tensor_contract`：统一检查 dtype、contiguous 和 NPU device。
2. `_resolve_layout`：解析 `tokens/query_heads/key_heads/rotary_dim/half_dim`，并校验二维布局和 head 对齐。
3. `_check_position_contract`：按 RoPE/MRoPE 模式校验 positions 与 section 的关系。

这些校验都是内存寻址和旋转语义需要的约束，不额外扩大输入契约。

### Kernel 侧设计

#### 1. 通用 apply kernel

`_mrope_apply_kernel` 对单个输入张量执行旋转。它根据 `rotary_mode` 和 `cache_mode` 选择 cos/sin 读取方式，并对 rotary 维度写入旋转结果，非 rotary tail 直接保留原值。

#### 2. MRoPE full half default pair kernel

`_mrope_full_half_default_2d_pair_kernel` 同时处理 query/key，适用于：

```text
MRoPE, head_size=128, rotary_dim=128, rotary_mode=half, cache_mode=default
```

该路径按 token 和 head block 分块，复用同一组 positions/cos/sin 处理 query/key。

#### 3. RoPE full half default pair kernel

`_rope_full_half_default_2d_pair_kernel` 适用于普通 RoPE 的主流 full rotary 场景：

```text
RoPE, head_size=128, rotary_dim=128, rotary_mode=half, cache_mode=default
```

#### 4. Half interleave64 pair kernel

`_mrope_half_interleave64_2d_pair_kernel` 适用于 `rotary_dim=64`、`cache_mode=interleave` 的 MRoPE 场景。它只旋转前 64 维，tail 直接 copy。

#### 5. Interleave default pair kernel

`_mrope_interleave_default_2d_pair_kernel` 适用于 GPT-J 风格 interleave 旋转和 default cache 布局。

### 数据分块和内存优化策略

1. 主流 pair kernel 同时处理 query/key，减少重复读取 positions 和 cos/sin cache。
2. `head_block` 根据 token 数选择，兼顾小 token 解码和较大 token 批量场景。
3. 专门 kernel 覆盖主流 `head_size=128` 和 `rotary_dim=128/64`，通用 kernel 兜底其他合法组合。
4. tail 维度不参与旋转时直接搬运，避免额外计算。

### Tiling Key 规划策略

Triton-Ascend 版本通过 Python dispatch 选择 kernel：

| 条件 | Kernel |
| --- | --- |
| MRoPE, `head=128`, `rotary_dim=128`, `half/default`, `sum(section)=64` | `_mrope_full_half_default_2d_pair_kernel` |
| RoPE, `head=128`, `rotary_dim=128`, `half/default` | `_rope_full_half_default_2d_pair_kernel` |
| MRoPE, `head=128`, `rotary_dim=64`, `half/interleave`, `sum(section)=32` | `_mrope_half_interleave64_2d_pair_kernel` |
| MRoPE, `head=128`, `rotary_dim=128`, `interleave/default`, `sum(section)=64` | `_mrope_interleave_default_2d_pair_kernel` |
| 其他合法组合 | `_mrope_apply_kernel` 分别处理 query/key |

## 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Atlas A2 推理系列产品 | √ |

## 算子约束限制

1. `query/key/cos_sin_cache` 必须为 NPU contiguous `bfloat16` Tensor。
2. `positions` 必须为 NPU contiguous `int64` Tensor。
3. `query/key` 必须为二维，token 数一致，hidden 维为 `head_size` 的整数倍。
4. `head_size` 和 `rotary_dim` 必须为 32 的倍数，且 `rotary_dim <= head_size`。
5. MRoPE 模式下 `sum(mrope_section) == rotary_dim / 2`。
6. `[16,16,16,16]` section 仅支持 `cache_mode="default"`。

# 可维可测分析

## 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
| --- | --- | --- |
| 精度标准 | RoPE/MRoPE 输出按商用双标杆 L1 口径校验：高精度 CPU 结果作为真值，同精度 CPU 结果作为标杆，NPU 结果作为实际值，分别计算 MARE/MERE/RMSE 并要求误差比满足 L1 门限 | 任务书 |
| 性能标准 | public shape 目标整体性能优于 CANN/torch_npu 对应算子 | 任务书 |

## 测试设计

测试覆盖：

1. RoPE `[0,0,0]` 模式。
2. MRoPE `[16,24,24]`、`[24,20,20]`、`[8,12,12]`、`[16,16,16,16]`。
3. `rotary_mode="half"` 与 `"interleave"`。
4. `cache_mode="default"` 与 `"interleave"`。
5. `rotary_dim=128` 和 `rotary_dim=64`。

`tests/test_mrope.py` 使用同一贡献目录内的 `tests/test_mrope_precision_l1.py` 执行双标杆精度校验，不使用固定 `abs(diff) <= 0.02 + 0.02 * abs(ref)` 的单标杆宽松判定。

## 兼容性分析

本实现为 Triton-Ascend Python 入口，不改变仓库 CCE 算子 ABI。校验整理只改变代码组织，不改变任务书声明的二维 bfloat16 输入契约。
