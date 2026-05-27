# _linear_attn_decode_kernel 算子设计文档

## 一、需求背景
### 1.1 需求来源
依托vLLM社区开源算子适配贡献任务，基于原版Triton线性注意力解码算子，完成**昇腾NPU架构定制优化**，实现语义对齐、精度无损、性能极致压榨的Triton-Ascend版本算子落地。

### 1.2 背景介绍
#### 1.2.1 算子实现背景
`_linear_attn_decode_kernel` 参考vLLM社区原生Triton实现，面向大模型**解码阶段（Decoding）线性注意力**场景，适配KV Cache增量更新逻辑。
原生vLLM实现采用3D分块并行设计，偏向GPU硬件特性；本次针对昇腾NPU微架构，重构并行调度、指令执行顺序、访存流水线，**完全保留原始数学语义与计算精度**，做架构级性能优化。

#### 1.2.2 算子核心功能
算子应用于单Token解码线性注意力计算，核心能力：
- 加载当前Step Q/K/V向量
- 加载历史KV Cache矩阵
- 基于头级衰减系数实现KV Cache指数平滑更新
- 完成线性注意力矩阵向量乘计算
- 写回更新后KV Cache与注意力输出
- 支持Batch内Padding无效插槽跳过

# 1.2.3 线性注意力解码算子实现分析

## 1.2.3.1 数学原理
在线性注意力解码（Linear Attention Decoding）计算中，基于KV Cache的增量更新机制，核心数学原理如下：

1. 计算当前Token的KV外积：
   $$kv_{outer} = k \cdot v^T$$
2. 对历史KV Cache施加指数衰减：
   $$decay = e^{-slope\_rate}$$
3. 融合新旧KV状态：
   $$kv_{new} = kv_{outer} + decay \cdot kv_{cache}$$
4. 计算线性注意力输出：
   $$out = q \cdot kv_{new}$$

整个过程无需计算Softmax，通过KV缓存复用实现增量解码，计算复杂度为O(d)，具备极低延迟特性。

## 1.2.3.2 Triton算子实现分析
本线性注意力解码Triton算子主逻辑如下：

以program_id(axis=0)对应batch索引，以program_id(axis=1)对应head索引，以program_id(axis=2)对应维度分块索引；
加载当前batch的slot_idx，若为-1则跳过padding序列；
加载当前head的衰减系数slope_rate；
构造Q/K/V与KV Cache的维度偏移量，并生成边界防护mask；
根据batch、head、dim_block索引计算访存基地址；
加载Q、K、V向量与历史KV Cache数据；
计算K、V外积得到局部KV矩阵；
将衰减后的历史KV Cache与新计算KV矩阵融合；
执行Q与新KV矩阵的矩阵向量乘，得到注意力输出；
将更新后的KV矩阵写回缓存，将注意力结果写回输出张量。

该实现的优点是采用3D并行设计，充分利用昇腾NPU多核并行能力，所有访存均携带边界mask，满足硬件零越界容错要求；缺点是需根据硬件特性配置合适的BLOCK_SIZE以达到最优性能。
## 1.2.3.3 vLLM社区Triton参考实现流程图
![2ec4d28acfa686686696652e968bb822.jpg](https://raw.gitcode.com/user-images/assets/9663486/e9c3cf7d-1a42-4cd1-91aa-3b4df8e4274e/2ec4d28acfa686686696652e968bb822.jpg '2ec4d28acfa686686696652e968bb822.jpg')
## 二、需求分析
### 2.1 外部组件依赖
- 框架依赖：vLLM解码调度框架、KV Cache管理模块
- 运行时依赖：PyTorch、Triton-Ascend JIT编译运行时
- 硬件依赖：昇腾Atlas A2/A3训练系列NPU

### 2.2 内部适配模块
适配Triton-Ascend接口规范、Stride寻址逻辑、编译期常量约束，对齐vLLM调用入参格式，上层框架无需修改可无缝接入。

### 2.3 需求模块设计
#### 2.3.1 算子原型
##### 输入输出定义
| 名称 | 类别 | dtype | 布局 | 逻辑Shape | 说明 |
|------|------|-------|------|-----------|------|
| q_ptr | 输入 | fp16/fp32/bf16 | ND | [B, H, D] | 当前Token查询向量 |
| k_ptr | 输入 | fp16/fp32/bf16 | ND | [B, H, D] | 当前Token键向量 |
| v_ptr | 输入 | fp16/fp32/bf16 | ND | [B, H, D] | 当前Token值向量 |
| slope_rate | 输入 | fp32 | ND | [H] | 注意力头级衰减系数 |
| slot_idx | 输入 | int64 | ND | [B] | Batch插槽索引，-1为Padding无效位 |
| xxx_stride | 输入 | int64 | 标量 | - | 各维度内存步长，通用寻址 |
| D | 编译常量 | int | - | - | 单头维度大小 |
| BLOCK_SIZE | 编译常量 | int | - | - | 兼容原版入参，内部未使用 |
| B | 编译常量 | int | - | - | Batch Size |
| H | 编译常量 | int | - | - | 注意力头数 |
| kv_cache_ptr | 输入/输出 | fp16/fp32/bf16 | ND | [B, H, D, D] | 历史KV缓存矩阵 |
| output_ptr | 输出 | fp16/fp32/bf16 | ND | [B, H, D] | 线性注意力解码输出 |
##### 输入输出语义
- `q/k/v[batch, head, dim]`：单Token解码对应批次、头的Q/K/V向量
- `kv_cache[slot_id, head, d0, d1]`：按插槽索引存储的历史KV外积矩阵
- `slope_rate[head]`：每个注意力头独立衰减系数，用于KV Cache平滑更新
- `slot_idx[batch]`：映射Batch到物理KV缓存插槽，值为-1跳过无效Batch
- `output[batch, head, dim]`：经KV Cache加权后的线性注意力输出向量

#### 2.3.2 算子约束
- **硬件约束**：仅支持昇腾Atlas A2/A3训练系列
- **类型约束**：Q/K/V/输出支持fp16/bf16/fp32，衰减系数固定fp32保精度
- **编译约束**：D/BLOCK_SIZE/B/H 必须为Triton编译期常量
- **维度约束**：B≥1、H≥1、D为64/128标准头维度
- **内存约束**：输入Tensor需连续内存布局，适配Stride偏移寻址
- **Grid约束**：硬件单维任务数不超过65535

---

## 三、需求详细设计
### 3.1 使能方式
- 运行环境：PyTorch + Triton-Ascend JIT
- 接入方式：Python封装层根据Tensor形状自动计算Grid与编译常量，调用Triton Kernel
- 部署形态：JIT即时编译，无ATC、Aclnn、子图切分依赖

### 3.2 需求总体设计
#### 3.2.1 Host侧设计
##### 3.2.1.1 分核策略
- 原生vLLM：采用`3D Grid(B, H, D//BLOCK_SIZE)`，维度分块并行
- 昇腾优化版：采用`1D Grid(B×H, 1, 1)`
  每个线程负责一个独立`(batch, head)`，单核完成全维度计算，无分块、无多核同步开销，负载均衡。

##### 3.2.1.2 数据分块与内存优化策略
1. 取消D维度分块，一次性完整加载[D]维Q/K/V与[D,D]维KV Cache
2. 基于Stride静态计算访存地址，适配任意合法内存布局
3. 所有Load操作连续下发，利用昇腾MTE并发搬运，实现访存与计算流水线重叠
4. UB空间估算：单线程中间数据约5KB，远低于Vector Core 192KB UB上限

##### 3.2.1.3 Host侧路径选择策略
算子逻辑单一，无分支场景，固定单一路径执行。

#### 3.2.2 Kernel侧设计
##### 3.2.2.1 原生vLLM Kernel逻辑简述
1. 3D ProgramID分别对应Batch、Head、维度分块索引
2. D维按BLOCK_SIZE切分，单线程仅处理局部块
3. 大量Mask做边界防护，冗余分支指令多
4. KV Cache加载后置，访存与计算串行，流水线气泡多
5. 分块计算后需隐式拼接，硬件调度开销大

##### 3.2.2.2 优化版Kernel执行流程
```mermaid
flowchart TD
A[获取1D ProgramID] --> B[映射batch_id/head_id]
B --> C[加载slot_idx，Padding无效位跳过]
C --> D[构造Q/K/V/KV Cache维度偏移量]
D --> E[连续并发加载q/k/v/kv_cache_old]
E --> F[加载衰减系数，计算指数衰减值]
F --> G[计算K×V外积得到D×D矩阵]
G --> H[KV Cache衰减融合更新]
H --> I[Q与KV Cache矩阵向量求和]
I --> J[连续写回KV Cache与注意力输出]
```



## 四、特性交叉分析
本算子为解码态线性注意力核心算子，依赖上游 QKV 生成与 KV Cache 管理，输出供后续 Norm/FFN 使用，与 vLLM 计算逻辑完全兼容。

---

## 五、可维可测分析
### 5.1 精度标准\性能标准

 	  | 验收标准 | 描述                                            |
 	  |--------|------------------------------------------------|
 	  | 精度标准 | 测试脚本中test_context_fwd_kernel执行通过              |
 	  | 性能标准 | 测试脚本中test_perf执行后op_statistic.csv中算子用时≤4.471 usus |

### 5.2 兼容性
- 接口兼容 vLLM 原生调用
- 硬件兼容昇腾 A2/A3
- 框架兼容 PyTorch + Triton-Ascend

---
