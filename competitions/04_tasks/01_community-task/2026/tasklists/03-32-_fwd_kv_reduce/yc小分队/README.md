### 1.1 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| Atlas A2 训练系列产品 | √ |
| Atlas A3 训练系列产品 | √ |

### 1.2 功能说明

- **算子功能**：面向线性注意力推理场景的 KV 分块指数衰减归约 Triton 核函数。按序列块时序逆向滚动更新 KV_HISTORY，逐块完成 KV 外积加权累加；采用仅 B*H 一维分核、核内 d/e 二维分片循环设计。
- **计算公式**：
  - `block_decay_h = exp(-s_h * BLOCK)`
  - `KV_hist^(i) = block_decay_h * KV_hist^(i+1) + KV_block^(i)`
- **处理流程**：按 NUM_BLOCK 逐块迭代更新，每块计算后原地回写 KV 张量，最终输出更新后的 KV_HISTORY 全局状态。

### 1.3 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据形状 |
| :--- | :--- | :--- | :--- | :--- |
| S | 输入 | 每个注意力头的衰减系数 | float32 | [H] |
| KV | 输入输出 | 各时序块 KV 外积张量，算子原地回写历史 KV 值 | float16/float32/bfloat16 | 一维展平 [B,H,NUM_BLOCK,d,e] |
| KV_HISTORY | 输入输出 | 跨块累加更新后的 KV 历史状态矩阵 | float16/float32/bfloat16 | 一维展平 [B,H,d,e] |
| b | 属性 | 批次大小 | int32 | 标量 |
| h | 属性 | 注意力头数量 | int32 | 标量 |
| n | 属性 | 序列总长度 | int32 | 标量 |
| d | 属性 | KV 外矩阵第一维维度 | int32 | 标量 |
| e | 属性 | KV 外矩阵第二维维度 | int32 | 标量 |
| BLOCK | 属性 | 单块序列长度 | int32 | 标量 |
| NUM_BLOCK | 属性 | 序列总块数 | int32 | 标量 |
| D_FBLOCK | 属性 | 核内 d 维度分片大小 | int32 | 标量 |
| E_FBLOCK | 属性 | 核内 e 维度分片大小 | int32 | 标量 |

### 1.4 约束说明

- **分核约束**：仅使用 B*H 一维 ProgramID 并行。
- **内存约束**：通过核内 D_FBLOCK/E_FBLOCK 分片循环加载计算，规避 NPU UB 片上内存溢出。
- **布局约束**：KV、KV_HISTORY 以一维展平传入，内核通过自定义步长做多维逻辑偏移寻址。
- **维度约束**：序列总长 n 必须可被 BLOCK 整除，保证 NUM_BLOCK 为合法整数。
- **精度约束**：衰减系数固定 float32，计算中间统一升为 float32，输入输出支持 fp16/fp32/bf16。

### 1.5 调用说明

| 调用方式 | 说明 |
| :--- | :--- |
| python 调用 | 调用 launch_fwd_kv_reduce 入口函数执行算子 |

### 1.6 文件说明

- `_fwd_kv_reduce.py`：Triton 核函数定义 + launch 调用封装函数；
- `test_accuracy_fwd_kv_reduce.py`：算子精度对标 Torch 参考实现测试脚本；
- `test_benchmark_fwd_kv_reduce.py`：NPU 性能测速、Triton 与原生 Torch 耗时对比脚本。

### 1.7 贡献说明

| 贡献者 | 贡献方 | 贡献算子 | 贡献时间 | 贡献内容 |
| :--- | :--- | :--- | :--- | :--- |
| yc 小分队 | 个人 | fwd_kv_reduce | 2026/5/25 | 昇腾 NPU 适配、单 BH 一维分核、KV 分块指数衰减归约全流程 Triton 实现 |
