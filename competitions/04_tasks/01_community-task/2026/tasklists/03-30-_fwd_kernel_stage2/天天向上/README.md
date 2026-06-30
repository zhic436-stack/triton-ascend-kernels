### 1.1 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| Atlas A2 训练系列产品 | √ |
| Atlas A3 训练系列产品 | √ |

### 1.2 功能说明

- **算子功能**：面向解码注意力（decode attention）第二阶段的 Triton 核函数。将第一阶段按 KV split 并行计算得到的局部 softmax 结果进行跨 split 归约，得到最终的全局注意力输出和 log-sum-exp 值。采用 1D Grid 分核、核内 Online Softmax 在线归约设计。
- **计算公式**：
  - `n_e_max = max(tlogic, e_max)`
  - `re_scale = exp(e_max - n_e_max)`
  - `exp_logic = exp(tlogic - n_e_max)`
  - `acc = acc * re_scale + exp_logic * tv`
  - `e_sum = e_sum * re_scale + exp_logic`
  - `o = acc / e_sum`
  - `lse = e_max + log(e_sum)`
- **处理流程**：按 NUM_KV_SPLITS 逐 split 迭代归约，每个 program 处理一个 (batch, head) 对，最终输出全局注意力输出 o 和 log-sum-exp 值 lse。

### 1.3 参数说明

| 参数名 | 输入/属性/输出 | 描述 | 数据类型 | 数据形状 |
| :--- | :--- | :--- | :--- | :--- |
| Mid_O | 输入 | 各 split 的局部归约结果（前 Lv 为加权输出，第 Lv 为 log-sum-exp） | float32 | 一维展平 [batch, num_heads, NUM_KV_SPLITS, Lv+1] |
| B_Seqlen | 输入 | 各序列的实际 KV 长度 | int32 | [batch] |
| NUM_KV_SPLITS | 属性 | KV split 数量（编译期常量） | int32 | 标量 |
| BLOCK_DV | 属性 | V 维度对齐到 2 的幂的值（编译期常量） | int32 | 标量 |
| Lv | 属性 | V 维度实际大小（编译期常量） | int32 | 标量 |
| NUM_HEADS | 属性 | 注意力头数（编译期常量，1D Grid 模式需要） | int32 | 标量 |
| o | 输出 | 最终全局注意力输出 | float32 | 一维展平 [batch, num_heads, Lv] |
| lse | 输出 | 全局 log-sum-exp 值 | float32 | 一维展平 [batch, num_heads] |

### 1.4 约束说明

- **分核约束**：使用 1D Grid `(batch * num_heads,)` 并行，核内通过 `pid // NUM_HEADS` 和 `pid % NUM_HEADS` 反推 batch 和 head 索引。
- **循环约束**：使用 `tl.range()` 遍历 KV split，支持 Triton-Ascend 编译器软件流水线化。
- **布局约束**：Mid_O、o、lse 以一维展平传入，内核通过自定义步长做多维逻辑偏移寻址。
- **精度约束**：计算中间统一使用 float32，输入输出支持 fp32/fp16。

### 1.5 调用说明

| 调用方式 | 说明 |
| :--- | :--- |
| python 调用 | 调用 launch_fwd_kernel_stage2 入口函数执行算子 |

### 1.6 文件说明

- `_fwd_kernel_stage2.py`：Triton 核函数定义 + launch 调用封装函数；
- `test_accuracy_fwd_kernel_stage2.py`：算子精度对标 Torch 参考实现测试脚本；
- `test_benchmark_fwd_kernel_stage2.py`：NPU 性能测速、Triton 与原生 Torch 耗时对比脚本。

### 1.7 贡献说明

| 贡献者 | 贡献方 | 贡献算子 | 贡献时间 | 贡献内容 |
| :--- | :--- | :--- | :--- | :--- |
| 天天向上 | 个人 | fwd_kernel_stage2 | 2026/6/5 | 昇腾 NPU 适配、1D Grid 分核、Online Softmax 跨 split 归约全流程 Triton 实现 |
