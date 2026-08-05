### 1.1 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| Atlas A2 训练系列产品 | √ |
| Atlas A3 训练系列产品 | √ |

### 1.2 功能说明

- **算子功能**：面向注意力状态合并（merge attention states）的 Triton 核函数。将 prefix（上下文）和 suffix（新生成 token）两部分注意力结果通过 log-sum-exp 加权合并为全局一致输出。采用 1D Grid 分核、预计算基地址优化设计。
- **计算公式**：
  - `max_lse = max(p_lse, s_lse)`
  - `p_se = exp(p_lse - max_lse)`
  - `s_se = exp(s_lse - max_lse)`
  - `out_se = p_se + s_se`
  - `p_scale = p_se / out_se`
  - `s_scale = s_se / out_se`
  - `output = prefix_output * p_scale + suffix_output * s_scale`
  - `output_lse = log(out_se) + max_lse`（可选）
- **处理流程**：每个 program 处理一个 (token, head) 对，加载 prefix/suffix 的 lse 标量计算缩放因子，加载 prefix/suffix 的输出向量执行加权合并，写出全局注意力输出和可选的 log-sum-exp 值。

### 1.3 参数说明

| 参数名 | 输入/属性/输出 | 描述 | 数据类型 | 数据形状 |
| :--- | :--- | :--- | :--- | :--- |
| prefix_output | 输入 | prefix 部分的局部注意力输出 | float32/float16 | [NUM_TOKENS, NUM_HEADS, HEAD_SIZE] |
| prefix_lse | 输入 | prefix 部分的 log-sum-exp 值 | float32 | [NUM_HEADS, NUM_TOKENS] |
| suffix_output | 输入 | suffix 部分的局部注意力输出 | float32/float16 | [NUM_TOKENS, NUM_HEADS, HEAD_SIZE] |
| suffix_lse | 输入 | suffix 部分的 log-sum-exp 值 | float32 | [NUM_HEADS, NUM_TOKENS] |
| HEAD_SIZE | 属性 | 注意力头维度大小（编译期常量） | int32 | 标量 |
| PADDED_HEAD_SIZE | 属性 | HEAD_SIZE 对齐到 2 的幂的值（编译期常量） | int32 | 标量 |
| OUTPUT_LSE | 属性 | 是否输出合并后的 log-sum-exp（编译期常量） | bool | 标量 |
| NUM_HEADS | 属性 | 注意力头数（编译期常量，1D Grid 模式需要） | int32 | 标量 |
| NUM_TOKENS | 属性 | token 数量（编译期常量，lse 寻址需要） | int32 | 标量 |
| output | 输出 | 合并后的全局注意力输出 | float32/float16 | [NUM_TOKENS, NUM_HEADS, HEAD_SIZE] |
| output_lse | 输出 | 合并后的全局 log-sum-exp 值 | float32 | [NUM_HEADS, NUM_TOKENS] |

### 1.4 约束说明

- **分核约束**：使用 1D Grid `(num_tokens * num_heads,)` 并行，核内通过 `pid // NUM_HEADS` 和 `pid % NUM_HEADS` 反推 token 和 head 索引。
- **布局约束**：prefix_output、suffix_output、output 以 [NUM_TOKENS, NUM_HEADS, HEAD_SIZE] 布局传入；prefix_lse、suffix_lse、output_lse 以 [NUM_HEADS, NUM_TOKENS] 布局传入（head 在前、token 在后）。
- **精度约束**：计算中间统一使用 float32，输入输出支持 fp32/fp16。

### 1.5 调用说明

| 调用方式 | 说明 |
| :--- | :--- |
| python 调用 | 调用 launch_merge_attn_states_kernel 入口函数执行算子 |

### 1.6 文件说明

- `merge_attn_states_kernel.py`：Triton 核函数定义 + launch 调用封装函数；
- `test_accuracy_merge_attn_states_kernel.py`：算子精度对标 Torch 参考实现测试脚本；
- `test_benchmark_merge_attn_states_kernel.py`：NPU 性能测速、Triton 与原生 Torch 耗时对比脚本。

### 1.7 贡献说明

| 贡献者 | 贡献方 | 贡献算子 | 贡献时间 | 贡献内容 |
| :--- | :--- | :--- | :--- | :--- |
| 天天向上 | 个人 | merge_attn_states_kernel | 2026/6/13 | 昇腾 NPU 适配、1D Grid 分核、预计算基地址、log-sum-exp 加权合并全流程 Triton 实现 |
