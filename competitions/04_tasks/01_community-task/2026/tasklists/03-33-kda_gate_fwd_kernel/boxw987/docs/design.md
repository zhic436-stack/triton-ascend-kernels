# kda_gate_fwd_kernel算子设计文档

---

## 一、需求背景

### 1.1 需求来源

通过社区任务 `03-33` 完成 `kda_gate_fwd_kernel` 在 Triton-Ascend 仓内的实现、测试与设计文档交付。

### 1.2 背景介绍

#### 1.2.1 kda_gate_fwd_kernel算子实现优化

`kda_gate_fwd_kernel` 是 KDA attention 路径中的逐元素门控阶段，输入为门控张量 `g`、每个 head 的缩放参数 `A`，以及可选偏置 `g_bias`，输出为逐 head、逐通道变换后的门控结果。任务目标是在昇腾 NPU 上给出与上游 Triton 参考实现语义一致、能够直接回放官方任务资产、并满足官方测试脚本要求的 Triton-Ascend 版本。

主要参考内容如下：

- 社区任务 `03-33` 提供的官方 `.pt` 任务资产及测试脚本；
- 上游 vLLM 社区中的 Triton 参考实现；
- Triton-Ascend 仓内的 KDA gate 前向实现与验证入口。

该算子属于典型的小 shape 点式计算，不涉及跨 token 归约，不涉及跨 head 同步，主要工作集中在 tile 读取、可选 bias 融合、`softplus` 分段计算以及结果回写。

#### 1.2.2 kda_gate_fwd_kernel算子现状分析

##### 1.2.2.1 上游 Triton 参考实现支持的数据布局与输入输出语义

- 上游 `fused_kda_gate` 逻辑输入 `g` 形状为 `[..., H * D]`；
- 输入 `A` 形状为 `[H]`；
- 可选输入 `g_bias` 逻辑形状为 `[H * D]`；
- 输出形状为 `[..., H, D]`；
- 官方任务资产回放时，kernel 直接处理扁平缓冲区视图 `[buffer_rows, H * D]`，同时显式携带 `T/H/D/BT/BD/grid`；
- `T` 表示实际有效 token 行数，`buffer_rows` 允许包含 `padded rows`。

从当前任务形态看，主要计算热点不是复杂归约，而是如何在小规模 tile 上减少冗余访存、稳定编译路径并保证与官方 `.pt` 资产的启动参数保持一致。

##### 1.2.2.2 数学原理

设输入张量按 `t`、`h`、`d` 分别表示 token、head 与通道维，则：

1. 可选偏置融合：
   `x[t, h, d] = g[t, h, d] + g_bias[h, d]`，当 `g_bias` 不存在时退化为 `x = g`
2. head 缩放项：
   `scale[h] = -exp(A[h])`
3. `softplus` 变换：
   `softplus(x) = x`，当 `beta * x > threshold`
   `softplus(x) = (1 / beta) * log(1 + exp(beta * x))`，否则
4. 输出：
   `y[t, h, d] = scale[h] * softplus(x[t, h, d])`

由于 `softplus` 与指数运算对数值范围较敏感，中间计算统一提升到 `float32`，最终再按输出张量 dtype 回写。

##### 1.2.2.3 上游 Triton 参考实现分析

上游实现的主体逻辑如下：

1. 先将前导维展平成 token 维；
2. 使用 `grid = (cdiv(T, BT), H)` 启动 kernel；
3. 每个 program 处理一个 `(BT, D)` 子块；
4. 读取当前 head 的 `A[h]` 标量；
5. 读取 `g` 子块并可选叠加 `g_bias`；
6. 计算 `softplus` 分段表达式；
7. 将结果乘以 `-exp(A[h])` 并写回。

上游实现对 GPU 场景使用了 `@triton.autotune`。而当前仓面向官方任务资产和昇腾环境时，更强调以下几点：

- 需要保留显式的 `T/H/D/BT/BD/grid` 启动接口，便于直接回放任务资产；
- 需要把 `shape` 检查、`padded rows` 处理和显式 grid 传参放在 Host 封装层完成；
- 需要尽量减少编译期不确定性，保证 Ascend Triton 编译路径稳定；
- 需要将官方性能测试入口与外部性能观测入口解耦。

##### 1.2.2.4 kda_gate_fwd_kernel计算流程图

![图1 kda_gate_fwd_kernel计算流程图](assets/kda_gate_fwd_flow.png)

图 1 给出了 `kda_gate_fwd_kernel` 的核心计算流程。输入 `g` 先与可选 `g_bias` 完成逐元素融合，随后进入 `softplus` 分段计算路径；`A[h]` 在当前 head 范围内生成缩放项 `-exp(A[h])`，最终与 `softplus` 结果相乘并写回输出。该流程不存在跨 token 归约或跨 head 同步，适合采用二维 grid 组织的小规模点式计算实现。

对应的逻辑流程可进一步表示如下：

```text
开始
  -> 展平前导维，得到 T 和 H x D
  -> 计算 grid = (cdiv(T, BT), H)
  -> program 读取 i_t 和 i_h
  -> 加载 A[i_h]，计算 head 缩放项 -exp(A[i_h])
  -> 按 block_ptr 读取 g 子块
  -> 判断是否存在 g_bias
     -> 是：读取当前 head 的 g_bias 切片并广播相加
     -> 否：直接进入 softplus 计算
  -> 计算 softplus 分段表达式
  -> 乘以 head 缩放项
  -> 回写输出 y
结束
```

## 二、需求分析

### 2.1 外部组件依赖

不新增外部组件依赖，复用仓内既有的 PyTorch、Triton-Ascend 与 `torch_npu` 运行环境。

### 2.2 内部适配模块

为满足官方任务回放与仓内泛化验证，当前实现主要包含以下内部适配模块：

1. **Kernel计算模块**
   负责完成逐 head 缩放、可选 bias 融合、`softplus` 分段计算以及结果回写，是算子的核心执行单元。

2. **Host封装模块**
   负责完成输入形状检查、`T/H/D/BT/BD/grid` 等参数规整，以及任务资产直调接口与仓内泛化接口之间的衔接。

3. **功能验证模块**
   负责覆盖无 bias、有 bias、bf16 和 padded rows 等典型功能场景，验证算子输出语义的完整性。

4. **官方任务资产回放模块**
   负责直接加载任务 `.pt` 资产，对齐官方验收中的功能比对与 profiling 口径。

5. **性能采样模块**
   负责对官方任务资产回放路径进行 profiler 采样，为后续性能汇总与外部验收报告提供原始 trace。

### 2.3 需求模块设计

#### 2.3.1 算子原型

当前设计同时覆盖“官方任务资产直调接口”和“仓内通用封装接口”两种使用方式。

1. 输入/输出定义

| 名称 | 类别 | dtype | format | shape | 介绍 |
| --- | --- | --- | --- | --- | --- |
| `g` | 输入 | fp16/fp32/bf16 | ND | `[buffer_rows, H * D]` 或展平后的 `[T, H * D]` | 门控输入，kernel 内按 `(BT, D)` 子块读取 |
| `A` | 输入 | fp16/fp32/bf16 | ND | `[H]` | 每个 head 的缩放参数 |
| `g_bias` | 输入，可选 | fp16/fp32/bf16 | ND | `[H * D]` | 当前 head 的偏置向量 |
| `beta` | 属性 | float | - | 标量 | `softplus` 缩放参数 |
| `threshold` | 属性 | float | - | 标量 | `softplus` 线性切换阈值 |
| `T` | 属性 | int | - | 标量 | 有效 token 行数 |
| `H` | 属性 | int | - | 标量 | head 数 |
| `D` | 属性 | int | - | 标量 | 每个 head 的通道维度 |
| `BT` | 属性 | int | - | 标量 | token 方向分块大小 |
| `BD` | 属性 | int | - | 标量 | 通道方向分块大小 |
| `y` | 输出 | 与目标输出一致 | ND | `[buffer_rows, H * D]` 或重排后的 `[..., H, D]` | 输出结果 |

2. 输入输出语义

- 官方任务资产回放直接按 `.pt` 文件中给定的 `grid` 和输入参数启动原始 kernel 接口；
- `launch_kda_gate_fwd` 接收平铺后的 `[buffer_rows, H * D]` 缓冲区，并显式区分有效行数 `T` 与底层缓冲区总行数；
- `fused_kda_gate` 面向仓内上层调用，负责把 `[..., H * D]` 展平为 `[T, H * D]`，执行 kernel 后再还原为 `[..., H, D]`；
- 当 `g_bias is None` 时，kernel 走无 bias 编译路径；
- 当 `T < buffer_rows` 时，仅前 `T` 行参与计算，后续 `padded rows` 不写入有效结果。

#### 2.3.2 算子约束

- `g` 与 `y` 必须是二维扁平缓冲区，列维度必须满足 `H * D`；
- `A.numel()` 必须等于 `H`；
- 若存在 `g_bias`，则 `g_bias.numel()` 必须等于 `H * D`；
- `0 <= T <= min(g.shape[0], y.shape[0])`；
- `D` 为逻辑 head 维，`BD` 为块维度，通常取 `next_power_of_2(D)`；
- 中间计算使用 `float32`，最终输出按照 `y.dtype` 回写。

## 三、需求详细设计

### 3.1 使能方式

- 当前调用框架：
  - PyTorch + Triton-Ascend JIT
- 接口接入方式：
  - 仓内通过 Python 封装函数规整参数后调用 Triton kernel；
  - 官方任务资产通过 `.pt` 中保存的启动参数直接调起 kernel。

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

##### 3.2.1.1 调用封装与参数规整

Host 侧主要由两层封装组成：

- `launch_kda_gate_fwd`：
  面向官方任务资产与仓内平铺缓冲区接口，负责检查 `g/y/A/g_bias` 形状，推导或校验 `H/D`，并显式处理 `T` 与 `buffer_rows` 的关系；
- `fused_kda_gate`：
  面向仓内上层模块，负责将前导维展平、分配输出张量并调用 `launch_kda_gate_fwd`。

Host 侧参数规整的价值在于：

1. 把官方任务资产需要的平铺接口保留下来；
2. 把 `shape` 检查前置到 Python 层，降低 kernel 内无效分支；
3. 把 padded rows 控制统一为 `T`，避免不同测试入口重复处理。

##### 3.2.1.2 分块与网格组织

当前实现采用二维 grid：

```text
grid = (ceil_div(T, BT), H)
```

含义如下：

| 维度 | 逻辑含义 | 说明 |
| --- | --- | --- |
| `grid[0]` | token block 维 | 第 `i_t` 个 program 负责 `[i_t * BT, (i_t + 1) * BT)` 对应的 token 子块 |
| `grid[1]` | head 维 | 第 `i_h` 个 program 固定处理第 `i_h` 个 head |

默认分块策略由 Host 侧给出：

- `BT = min(128, max(16, next_power_of_2(min(T, 128))))`
- `BD = next_power_of_2(D)`

该策略与当前任务形态相匹配，优先保证：

- token 方向分块足够直接；
- head 维完全独立，无需跨 program 通信；
- `BD` 与 Triton block 访问保持对齐。

![图2 执行网格映射示意图](assets/kda_gate_fwd_grid_mapping.png)

图 2 展示了二维 grid 的映射方式。`grid[0]` 沿 token 方向切分有效行块，`grid[1]` 与 head 维一一对应，因此每个 program 都可以在不依赖其他 head 的情况下独立完成一个 `(BT, D)` 子块的处理。

##### 3.2.1.3 Host侧路径选择策略

Host 侧还承担三类路径选择：

1. **显式 grid/分块参数路径**
   当官方任务资产传入 `grid/BT/BD/H/D` 时，优先使用显式参数，保证回放路径与资产完全一致。

2. **有 bias / 无 bias 路径**
   `HAS_BIAS` 作为编译期常量传入 kernel，在无 bias 场景下裁掉额外访存。

3. **数学计算路径**
   当前提交统一使用 `tl.exp` / `tl.log` 完成指数与对数计算，确保实现与提交代码保持一致。

#### 3.2.2 Kernel侧设计

##### 3.2.2.1 Kernel实现描述

Kernel 采用二维 grid 组织方式，每个 program 固定处理一个 `(token_block, head)` 二元组。

核心步骤如下：

1. 读取 `i_t = program_id(0)`、`i_h = program_id(1)`；
2. 读取当前 head 的 `A[i_h]`，转换到 `float32` 后计算 `-exp(A[i_h])`；
3. 基于 `base = g + i_h * D` 构造 `g` 的 block pointer；
4. 基于 `base = y + i_h * D` 构造 `y` 的 block pointer；
5. 读取 `g` 的 `(BT, BD)` 子块并转为 `float32`；
6. 若 `HAS_BIAS=True`，读取当前 head 的偏置切片并广播相加；
7. 计算 `g_scaled = b_g * beta`，按 `threshold` 选择 `softplus` 的线性路径或对数路径；
8. 将 `softplus` 结果乘以 `-exp(A[i_h])`；
9. 通过 `boundary_check=(0, 1)` 回写 `y`。

其中两个实现点值得单独说明：

- `g` / `y` 通过 `tl.make_block_ptr` 访问，逻辑视图为 `(T, D)`，但底层基址直接建立在扁平缓冲区 `g + i_h * D`、`y + i_h * D` 上；
- `-exp(A[i_h])` 没有写成单条复合表达式，而是拆成“先指数、后乘负号”的形式，以降低 Ascend Triton 编译不稳定概率。

##### 3.2.2.2 Kernel执行映射与访存组织

Kernel 的执行逻辑可概括为如下流程：

```text
开始
  -> 读取 i_t 与 i_h
  -> 加载 A[i_h]，计算 -exp(A[i_h])
  -> 基于 g + i_h * D 构造 g block_ptr
  -> 基于 y + i_h * D 构造 y block_ptr
  -> 读取 g 子块并转换为 float32
  -> 判断是否存在 g_bias
     -> 是：读取当前 head 的 g_bias 切片并广播相加
     -> 否：直接进入 softplus 计算
  -> 计算 g_scaled = g * beta
  -> 判断 g_scaled 是否大于 threshold
     -> 是：走线性路径，sp = g
     -> 否：走对数路径，sp = (1 / beta) * log(1 + exp(g_scaled))
  -> sp 乘以 head 缩放项
  -> 按输出 dtype 回写 y
结束
```

![图3 单个 Program 数据块访存示意图](assets/kda_gate_fwd_tile_mapping.png)

图 3 展示了单个 program 的数据块访存组织方式。`g` 与 `y` 在逻辑上被解释为 `(T, D)` 的块状视图，但底层仍建立在扁平缓冲区上；当前 head 的 `g_bias` 切片和 `A[h]` 标量都只服务于该 program 负责的局部子块。通过这种组织方式，可以将读写路径稳定控制在当前 head 和当前 token block 范围内，减少无效访存和额外调度开销。

##### 3.2.2.3 与上游 Triton 参考实现差异分析

| 对比项 | 上游 Triton 参考实现 | 当前仓实现 | 目的 |
| --- | --- | --- | --- |
| Host接口 | 直接由 `fused_kda_gate` 展平后启动 kernel | 新增 `launch_kda_gate_fwd`，保留任务资产直调接口 | 对齐官方 `.pt` 资产回放方式 |
| 分块选择 | 依赖 `@triton.autotune` 选择 `BT` | 允许显式传入 `BT/BD/grid`，默认值由 Host 计算 | 降低编译与复现不确定性 |
| padded rows 处理 | 上游接口默认按真实 `T` 运行 | 显式引入 `T` 与 `buffer_rows` 区分 | 兼容官方任务资产中的有效行语义 |
| 编译稳定性 | `-tl.exp(A[h])` 直接出现在表达式中 | 拆分为“先 exp、后乘负号” | 降低 Ascend 编译异常概率 |
| 数学计算路径 | 默认 `tl.exp/tl.log` | 保持 `tl.exp/tl.log` 实现 | 保证文档描述与当前提交代码一致 |

上述差异不改变算子数学语义，主要用于增强官方任务回放兼容性、Ascend 编译稳定性和仓内测试可维护性。

### 3.3 支持硬件

Atlas A2/A3 训练系列产品。

### 3.4 算子约束限制

| 约束项 | 约束内容 | 说明 |
| --- | --- | --- |
| `g` / `y` | 必须为二维扁平缓冲区 | 逻辑视图为 `[buffer_rows, H * D]` |
| `A` | 长度必须等于 `H` | 每个 head 一个缩放参数 |
| `g_bias` | 若存在，长度必须为 `H * D` | 按 head 切片后广播 |
| `T` | `0 <= T <= min(g_rows, y_rows)` | 仅前 `T` 行参与计算 |
| `D` | 为逻辑 head 维度 | kernel 内按 `(T, D)` 视图组织 |
| `BD` | 一般取 `next_power_of_2(D)` | 便于 block 访问对齐 |
| `HAS_BIAS` | 编译期常量 | 裁剪 bias 路径 |
| `beta` / `threshold` | 需与调用侧保持一致 | 控制 `softplus` 分段行为 |
| 中间计算 | `float32` | 保证数值稳定性 |
| 输出回写 | 按 `y.dtype` 转换 | 与上层接口保持一致 |

## 四、特性交叉分析

`kda_gate_fwd_kernel` 位于 KDA attention 路径的门控阶段，其输入输出与上下游模块存在如下交叉关系：

1. `g` 的列维度必须能够被解释为 `H * D`，否则无法按 head 切分；
2. `A[h]` 只在当前 head 范围内使用，因此 head 维天然可并行；
3. `g_bias` 是可选路径，要求同一套代码同时覆盖有 bias 与无 bias 两种形态；
4. 官方任务资产回放依赖显式 `grid` 与平铺 `input_data`，仓内泛化接口依赖 `fused_kda_gate` 的自动展平能力；
5. 性能验收以官方任务资产 profiling 路径为准，外部性能观测结果仅作为补充说明，不替代官方口径。

因此，设计上必须同时兼顾“任务资产回放路径”和“仓内通用封装路径”，而不能只面向单一接口形态进行实现。

## 五、可维可测分析

### 5.1 精度标准 / 性能标准

| 验收项 | 描述 | 验收要求 |
| --- | --- | --- |
| 精度标准 | 与官方任务资产中的参考输出逐元素比对 | `float16`：`atol=1e-3`、`rtol=1e-3`；`bfloat16`：转 `float32` 后比较，`atol=5e-3`、`rtol=5e-3`；`float32`：`atol=1e-5`、`rtol=1e-5` |
| 性能标准 | 官方任务资产 profiling trace | 当前提交提供 profiler trace 采样入口；官方目标口径为 `target_us = 3.836 us`，最终达标结论以外部汇总结果和测试报告为准 |
| 功能标准 | 与任务给定 kernel 语义保持一致 | 支持无 bias / 有 bias、有效行与 padded rows 共存、官方 `.pt` 资产直调三类核心场景 |

正式验收时，精度以官方任务资产输出比对结果为准；性能以官方 profiling 汇总结果和外部测试报告为准。本提交本身不内置 `best_avg_us` 判定脚本。

**精度比对方法**：

1. 直接加载官方 `.pt` 任务资产中的 `input_data`、`grid` 和 `gpu_output`；
2. 按资产给定的 grid 启动 `kda_gate_fwd_kernel`；
3. 将 kernel 输出与资产中给定参考输出做逐元素比对；
4. 按输出 dtype 套用对应容差门限：
   `float16` 使用 `atol=1e-3`、`rtol=1e-3`；
   `bfloat16` 先转 `float32`，再使用 `atol=5e-3`、`rtol=5e-3`；
   `float32` 使用 `atol=1e-5`、`rtol=1e-5`。

**精度测试用例设计**：

| 用例编号 | 数据类型 | 是否带 bias | 输入形态 | 验证重点 |
| --- | --- | --- | --- | --- |
| 1 | float16 | 否 | 官方 `.pt` 任务资产 | 核对任务主路径输出与参考结果一致 |
| 2 | float16 | 是 | 仓内泛化输入 | 验证 bias 融合路径正确性 |
| 3 | bfloat16 | 是 | 仓内泛化输入 | 验证 bf16 输入场景的数值稳定性 |
| 4 | float32 | 是 | 仓内泛化输入 | 验证高精度路径与参考实现一致 |
| 5 | float32 | 是 | 含 padded rows 的平铺缓冲区 | 验证仅前 `T` 行参与计算，尾部 padding 保持不变 |

**性能测试用例设计**：

| 用例编号 | 场景 | 测试目标 | 判定方式 |
| --- | --- | --- | --- |
| 1 | 官方任务资产 profiling | 采集性能 trace，供后续外部汇总使用 | 执行 profiler 采样并导出 trace 文件 |

### 5.2 兼容性分析

当前实现的兼容性体现在以下几个方面：

- 兼容官方任务资产直调接口，能够直接使用 `.pt` 中保存的 `grid` 与 `input_data`；
- 兼容仓内通用调用接口，支持通过 `fused_kda_gate` 自动展平前导维；
- 兼容有 bias 与无 bias 两类输入场景；
- 兼容 padded rows 输入，通过 `T` 限制有效计算范围；
- 兼容 `fp16 / fp32 / bf16` 主要数据类型场景；
- 兼容当前提交中的默认数学计算路径。
