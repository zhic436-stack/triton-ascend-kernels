# moe_gating_topk 算子详细设计文档

------

## 1. 基本信息

|     项目     |                             内容                             |
| :----------: | :----------------------------------------------------------: |
|   算子名称   |                      moe_gating_topk                         |
|   算子功能   | 混合专家系统（MoE）的门控打分归一化、组得分计算、专家筛选与归一化 |
|   实现语言   |                   Triton DSL + Python 封装                   |
|   运行环境   |                Ascend PyTorch + Triton-Ascend                |
| 支持数据类型 |            float32, float16, bfloat16 (NPU Tensor)           |
|   精度要求   |  y_max_abs_diff <= 1e-3, norm_max_abs_diff <= 1e-3, 激活专家索引值 (expert_idx_out) 必须与AscendC实现完全一致 |
|   性能要求   |                不低于 PyTorch 原生及 NPU 算子性能             |

------

## 2. 功能详细描述

### 2.1 核心功能

MoE 门控算子负责在混合专家网络中为每个 Token 计算并筛选出最优的专家的激活权重及其索引。该算子支持以下功能：

1. **打分归一化 (Normalization)**:
   - **Softmax** ($norm\_type = 0$):
     $$
     \operatorname{Softmax}(x_{i,j}) = \frac{e^{x_{i,j}}}{\sum_{k} e^{x_{i,k}}}
     $$
   - **Sigmoid** ($norm\_type = 1$):
     $$
     \operatorname{Sigmoid}(x_{i,j}) = \frac{1}{1 + e^{-x_{i,j}}}
     $$

2. **添加偏置 (Bias Addition)**:
   可选添加偏置项 $bias\_optional$，用作最终选择专家时的辅助打分：
   $$
   \operatorname{choice}_{i,j} = \operatorname{norm}_{i,j} + bias_j
   $$

3. **组得分计算 (Group Score)**:
   将专家划分为若干组。每个组包含 $epg = num\_experts / group\_count$ 个专家。
   - **最大值模式** ($group\_select\_mode = 0$):
     $$
     \operatorname{group\_score}_{i,g} = \max_{j \in \operatorname{group}(g)} \operatorname{choice}_{i,j}
     $$
   - **Top-2 之和模式** ($group\_select\_mode = 1$):
     $$
     \operatorname{group\_score}_{i,g} = \operatorname{top1\_choice}_{i,g} + \operatorname{top2\_choice}_{i,g}
     $$

4. **两阶段专家选择**:
   - **第一阶段**: 从 $group\_count$ 个组中，挑选出得分最高的前 $k\_group$ 个组。
   - **第二阶段**: 将未被选中的组内的所有专家的选择分数设为 $-\infty$。在剩余保留的专家中，挑选出打分最高的前 $k$ 个专家。

5. **后处理**:
   - **重新归一化 (Renormalization)**: 若 $norm\_type = 1$，则对最终挑选出的 $k$ 个专家的归一化分值进行重新归一化：
     $$
     y_{i,s} = \frac{\operatorname{norm}_{i,\operatorname{idx}(s)}}{\sum_{m=1}^k \operatorname{norm}_{i,\operatorname{idx}(m)} + eps}
     $$
   - **缩放**: 将最终激活的门控权重乘以 $routed\_scaling\_factor$。

### 2.2 维度语义

- 输入 `x` 维度为 `[num_tokens, num_experts]`，其中每一行代表一个 Token 在各个专家上的原始门控得分。
- 并行操作主要在 `num_tokens` （Token）维度进行。
- 输出的激活权重 `y_out` 与专家索引 `expert_idx_out` 保持 `[num_tokens, k]` 维度。

### 2.3 算子计算流程

1. 逐行通过 Triton 核心计算分块 Softmax/Sigmoid Stats 并完成归一化。
2. 将归一化的分数与偏置 bias 相加，计算出选择分数矩阵。
3. 利用 Triton 实现的快速 Top-K 计算，首先在组维度进行组得分排序与选择，筛选出激活的组 mask。
4. 将未选中组对应的选择打分屏蔽，并在保留的专家分值中计算出最终 Top-K 专家的 `expert_idx_out`。
5. 针对激活的 Top-K 专家，利用 `gather` 提取对应的归一化权重并进行可能重归一化以及路由缩放，得到最终输出 `y_out`。

### 2.4 典型场景示例

- 输入 `x` 为 `[16, 128]`（Token 数量 16，专家总数 128）
- 专家分组 `group_count = 8`，每个组有 16 个专家，激活组数 `k_group = 4`
- 从激活的 64 个专家中挑选最终的 `k = 8` 个专家，输出激活权重和激活专家索引。

------

## 3. 算子接口定义

### 3.1 Python 对外接口

```python
def moe_gating_top_k_triton(
    x: torch.Tensor,
    bias_optional: torch.Tensor | None,
    k: int,
    k_group: int,
    group_count: int,
    routed_scaling_factor: float,
    eps: float,
    group_select_mode: int = 1,
    renorm: bool = True,
    norm_type: int = 0,
    out_flag: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """
    Triton 实现的 MoE 门控 Top-K 算子

    参数：
        x:                     输入门控原始得分张量，2D [num_tokens, num_experts]
        bias_optional:         可选偏置张量，1D [num_experts]
        k:                     最终保留的 Top-K 激活专家数
        k_group:               筛选出的前 K 个专家组数
        group_count:           专家总分组数
        routed_scaling_factor: 路由权重的外部缩放因子
        eps:                   数值稳定项，避免除零
        group_select_mode:     组选择模式，0 代表 max，1 代表 top-2 之和
        renorm:                是否在 sigmoid 模式下对激活专家权重进行重归一化
        norm_type:             门控归一化选项，0 为 Softmax，1 为 Sigmoid
        out_flag:              是否返回全局的归一化门控打分矩阵

    返回：
        y_out:                 最终激活的门控权重，2D [num_tokens, k]，类型与 x 相同
        expert_idx_out:        最终激活的专家索引，2D [num_tokens, k]，int32 类型
        norm_out:              全局的归一化门控打分矩阵，[num_tokens, num_experts] 或 None
    """
```

### 3.2 参数约束

1. `x` 与 `bias_optional`（如果提供）必须同时位于 Ascend NPU 设备。
2. 维度限制：专家数 `num_experts` 上限不超过 2048。
3. 分组规则：`group_count` 必须大于 0 且能够整除 `num_experts`。
4. 范围约束：`1 <= k_group <= group_count` 且 `1 <= k <= k_group * (num_experts / group_count)`。
5. 组内专家数约束：当 `group_select_mode = 1`（即 top-2 之和模式）时，组内专家数必须至少为 2，即 `num_experts / group_count >= 2`。
6. 底层对齐约束：必须满足 `align32(num_experts / group_count) * group_count <= 2048`，其中 `align32(v) = ((v + 31) // 32) * 32`。

------

## 4. 实现原理

### 4.1 维度变换与切分

1. 输入 `x`：2D `[num_tokens, num_experts]`。在 Token（即 M 轴）进行 Grid 并行调度，每一行对应一个独立的处理线程。
2. `num_experts` 在 Triton 计算内核中以 `BLOCK_E = 256` 进行分块处理。

### 4.2 并行策略

- **Grid 调度**:
  - 第一阶段 (`_row_softmax_stats_kernel`): 启动一维 Grid 调度，大小为 `[num_tokens]`，并行计算每一行的 Softmax 指数和与最大值。
  - 第二阶段 (`_norm_and_choice_tiled_kernel`): 启动二维 Grid 调度，大小为 `[num_tokens, num_tiles]`，进行分块的归一化打分与加上偏置项的计算。
- **Top-K 串行化**: 每一行的 Top-K 采用分块加载、逐块更新局部极大值与其对应的专家索引的策略以满足并行和计算要求。

### 4.3 内存布局

- 输入和输出矩阵均采用连续行主序（Row-major）存储。
- Triton 核心计算按 `BLOCK_E` 大小循环提取，最大化利用昇腾芯片的 HBM 访存带宽和片上缓存。

### 4.4 融合计算

通过两个独立的融合 Triton 内核（`stats_kernel` 与 `norm_and_choice_kernel`），大幅度降低由于多核启动导致的 NPU 开销，将偏置相加与归一化完全融合在单次读取中完成。

------

## 5. 融合优化版本 (`kernel/moe_gating_topk_fused.py`)

基线版本（`moe_gating_topk.py`）将算子拆成多个 Triton kernel + 若干 PyTorch 算子（`topk` / `scatter` / `gather` / `masked_fill`），每个 Token 的中间结果（`norm_out`、`choice_scores`、`group_scores`、`masked_choice`）都要落回 HBM 再被下一个 kernel 读回，且 Top-K 选择走的是 host 端循环多次 launch 的 `_row_argmax_kernel`。在大 shape（如 `num_tokens=8191, num_experts=2048`）下，反复的 kernel launch 与 HBM 往返成为主要瓶颈。

`moe_gating_topk_fused.py` 是面向 Ascend NPU 的**单 kernel 全融合优化版本**，对外接口（`moe_gating_top_k_triton` / `moe_gating_top_k_reference`）与基线完全一致，可直接替换。

### 5.1 核心优化思路：单 kernel 端到端融合

将基线中的 8 个逻辑步骤——归一化、加偏置、组得分、Top-`k_group` 组选择、屏蔽非选中组、Top-`k` 专家选择、重归一化、缩放与写回——**全部融合进唯一的 `_moe_gating_topk_fused_single_kernel`**。整条流水在片上完成：

- 除可选的 `norm_out` 落盘外，`choice`、`group_scores`、`masked_choice`、`top_idx`、`top_norm` 等中间量全程驻留寄存器 / UB，不再往返 HBM。
- 全程只有一次 kernel launch，彻底消除基线中按 `k` / `k_group` 多次 launch `_row_argmax_kernel` 的开销。
- Bias 与 Token 无关，在 Token 循环外一次性加载（`bias_2d_const`），供本 program 内所有 Token 复用。

### 5.2 切分策略：固定核数 Grid + 动态 BLOCK_M

与基线 "grid = `[num_tokens]`，一行一个 program" 不同，融合版采用**静态均分到向量核**的范式：

1. Grid 强行固定为 NPU 向量核数：

   ```python
   TARGET_BLOCK_DIM = triton.runtime.driver.active.utils\
       .get_device_properties("npu")["num_vectorcore"]
   grid = (TARGET_BLOCK_DIM,)
   ```

2. 每个 program 负责的 Token 数动态计算：`BLOCK_M = cdiv(num_tokens, TARGET_BLOCK_DIM)`。
3. 因为 `BLOCK_M` 随输入动态变化，它**从 `tl.constexpr` 降级为普通入参**，kernel 内用 `tl.range(0, BLOCK_M)` 顺序处理本核负责的 Token。
4. 越界 Token（`token_id >= num_tokens`）通过 `token_in_range` 走 "安全分支"（地址钳到 0、mask 置假），保证尾核多算的行不会越界写。

这样 program 数始终等于硬件核数，调度与 AI Core 1:1 对齐，避免 `num_tokens` 很大时产生海量 program 的调度压力。

### 5.3 专家维度的 2D 块化布局

不再按 `BLOCK_E=256` 线性分块，而是把专家维直接组织成 `[group_count, experts_per_group]` 的 2D 形状，块大小取下一个 2 的幂：

- `BLOCK_G = next_pow2(group_count)`
- `BLOCK_EPG = next_pow2(experts_per_group)`
- `MAX_K = next_pow2(k)`，用于在固定长度的 `k_axis` 上做 Top-K 写位。

`offs_2d = offs_g[:, None] * experts_per_group + offs_epg[None, :]` 直接给出每个专家在原始 `num_experts` 维上的扁平索引，配合 `expert_mask_2d` 同时屏蔽组越界、组内越界与总专家数越界。该布局让"组得分"与"组选择"天然落在 2D 张量的两个轴上，无需 reshape 或额外 kernel。

### 5.4 片上 Top-K 选择（迭代取最大 + tie-break）

组选择与专家选择均采用 "迭代取最大值并屏蔽" 的策略，全部在 kernel 内完成：

- **Top-`k_group` 组**：循环 `K_GROUP` 次，每次取 `group_scores` 最大值，用 `tl.min(cand_idx)` 做**最小索引 tie-break**，选中后置 `-inf` 屏蔽。
- **Top-`k` 专家**：循环 `K` 次，在 2D `masked_choice` 上取全局最大，同样以最小扁平索引 tie-break，命中后将该专家置 `-inf`，并同步从 `norm_2d` 中提取对应归一化权重写入 `top_norm`。
- `group_select_mode=1`（top-2 之和）也在片上实现：先取每组 max1，排除 max1 后再取 max2，二者相加得到组得分。

tie-break 规则（取最小索引）与基线及 AscendC 保持一致，确保 `expert_idx_out` 完全对齐。

### 5.5 与基线版本的对比

| 维度 | 基线 `moe_gating_topk.py` | 融合版 `moe_gating_topk_fused.py` |
| :---: | :---: | :---: |
| Kernel 数 | 多 kernel（stats / norm_choice / argmax×k）+ PyTorch 算子 | **单 kernel 端到端** |
| Top-K 实现 | host 循环多次 launch `_row_argmax_kernel` + `torch.topk` | kernel 内迭代取最大，零额外 launch |
| 中间张量 | `choice_scores` / `group_scores` / `masked_choice` 落 HBM | 全程驻留寄存器 / UB（仅可选 `norm_out` 落盘）|
| Grid 策略 | `[num_tokens]`（行粒度） | 固定向量核数，`BLOCK_M` 动态均分 |
| 专家维布局 | `BLOCK_E=256` 线性分块 | `[BLOCK_G, BLOCK_EPG]` 2D 块化 |
| 适用场景 | 通用、可读性优先 | 大 shape 高吞吐 |

### 5.6 约束差异说明

融合版精简了入口校验（仅校验 `x.is_npu` 与 2D），其余规格约束（`num_experts <= MAX_EXPERTS_LIMIT`、整除、`k` / `k_group` 范围、`align32` 对齐等）与基线一致，**由调用方或测试用例保证**。`BLOCK_G * BLOCK_EPG` 受 UB 容量约束，因此仍需满足 `align32(experts_per_group) * group_count <= 2048` 的底层对齐限制。

------

## 6. 输出 Shape 推导规则

设输入 `x` 形状为 `[num_tokens, num_experts]`，则：

- `y_out`: `[num_tokens, k]`
- `expert_idx_out`: `[num_tokens, k]`
- `norm_out`: `[num_tokens, num_experts]`（当 `out_flag = True` 时）

------

## 7. 支持规格与约束

### 7.1 支持数据类型

|   数据对象    |             支持数据类型             |
| :-----------: | :----------------------------------: |
|       x       |  float32, float16, bfloat16 (NPU)    |
| bias_optional |           float32, float16           |
|     y_out     |        与 x 的数据类型相同           |
|expert_idx_out |                int32                 |
|   norm_out    |               float32                |

### 7.2 维度约束

- `num_experts` <= 2048。
- 专家分组必须严格整除。
- 满足底层 tiling 限制，即组内专家数对齐到 32 字节后的总量不超过 2048。

### 7.3 精度与性能

- 精度指标：
  - Triton 输出激活专家权重与 AscendC 的绝对误差最大值不超过 `1e-3`。
  - Triton 挑选出的激活专家索引与 AscendC实现完全一致。
------

## 8. 异常处理

|                      异常场景                      |           抛出异常           |
| :------------------------------------------------: | :--------------------------: |
|          x 与 bias_optional 设备不为 NPU           |         ValueError           |
|                x 维度不符合 2D 规格                 |         ValueError           |
|                 数据类型不属于浮点                 |         ValueError           |
|              num_experts 大于 2048                 |         ValueError           |
|         group_count 不能整除 num_experts           |         ValueError           |
|             k_group 超过分组范围限制               |         ValueError           |
|         k 超过激活范围或 k_group 限制范围          |         ValueError           |
|  group_select_mode = 1 时每组专家数少于 2 个       |         ValueError           |
|       bias_optional 长度不等于专家总量       |         ValueError           |

------

## 9. 测试用例设计

### 9.1 参数范围

- `num_tokens`: `[1, 128]` 随机范围。
- `num_experts`: `[32, 64, 128, 256, 512, 1024, 2048]` (正常用例)，以及核心维度溢出或奇数测试。
- `group_count`: 通过因数分解产生合法的分组数。
- `norm_type`: `[0, 1]` 随机选择。
- `dtype`: `[torch.float16, torch.bfloat16, torch.float32]` 随机配置，全面覆盖混合精度测试。

### 9.2 用例生成方式

在 `test_moe_gating_topk.py` 中预置了 150 个自动化生成的代表性用例：
1. **80 个常规正常场景用例**
2. **20 个核心维度溢出边界测试用例** (如 `num_experts` 处于 `[65536, 100000]`) 验证报错逻辑
3. **20 个非 2 的整数幂专家数用例**
4. **30 个针对各类参数与约束边界校验的测试用例** (如 `k_out_of_range` 等触发校验保护)

### 9.3 总用例数

**总用例数 = 150**。

### 9.4 测试比对方式

- 使用 PyTorch 手动实现的 Reference 对照，并与 `torch_npu.npu_moe_gating_top_k` 进行交叉验证。
- 精确比对三方的 `expert_idx_out` (索引一致性)、`y_out` (计算权重最大绝对误差) 和 `norm_out` 精度表现。

------

## 10. 交付物清单

1. `kernel/moe_gating_topk.py`：Triton 核心内核及接口实现（基线版本）
2. `kernel/moe_gating_topk_fused.py`：单 kernel 全融合优化版本（面向大 shape 高吞吐，接口与基线一致）
3. `tests/test_moe_gating_topk.py`：pytest 及 150 维自动化混合精度校验测试用例
4. 本详细设计文档 `README.md`
