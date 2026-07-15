# DynamicQuant 算子设计文档

## 需求背景

DynamicQuant 用于解码推理中的逐 token 动态量化。算子沿最后一维独立计算
每行绝对值最大值，输出量化后的整数张量与逐行 scale。本实现使用
Triton-Ascend，在 Atlas A2/Ascend 910C 上直接生成并执行自有 kernel。

## 需求分析

对输入二维 `[M,H]` 或三维 `[B,S,H]` 连续 NPU Tensor，将前置维度展平为
`rows`，但保持输出原 shape。输入支持 `float16` 和 `bfloat16`；属性
`dst_type` 支持：

- `int8`：`q_abs=127`，输出为 int8。
- `int4`：`q_abs=7`，逻辑值域为 `[-8,7]`，以未打包 int8 存储；为保持
  逻辑 INT4 布局约束，要求 `H % 8 == 0`。

每行计算：

```text
m[row] = max_h(abs(x[row, h]))
scale[row] = m[row] / q_abs
safe_m[row] = 1 if m[row] == 0 else m[row]
q[row, h] = x[row, h] * q_abs / safe_m[row]
```

`safe_m` 只保护除法，写出的 scale 始终来自原始 `m`，因此全零行的
scale 和量化输出都精确为零。极小非零值使 `q_abs/safe_m` 溢出为正无穷
时，kernel 根据实际行最大值在设备侧选择数值安全路径，不依赖输入分布
假设。

## 算子原型

```python
def dynamic_quant(
    x: torch.Tensor,
    dst_type: str = "int8",
) -> tuple[torch.Tensor, torch.Tensor]
```

| 参数 | 输入/输出/属性 | 数据类型 | shape/取值 | 说明 |
| --- | --- | --- | --- | --- |
| `x` | 输入 | float16, bfloat16 | `[M,H]` 或 `[B,S,H]` | NPU contiguous Tensor |
| `dst_type` | 属性 | string | `int8`, `int4` | 量化目标类型 |
| `output` | 输出 | int8 | 与 `x` 相同 | INT4 时为未打包逻辑值 |
| `scale` | 输出 | float32 | `x.shape[:-1]` | 每行原始最大绝对值除以 `q_abs` |

## 算子设计

Host 侧仅完成契约校验、输出申请、Vector Core 数查询和基于运行时元数据的
kernel dispatch。生产路径不会读取输入值到 Host，也不调用 PyTorch/torch_npu
whole-op、CPU、参考实现、vendor 自定义整算子或外部任务工件。

### Runtime owner dispatch

| 运行时条件 | Kernel/owner | 数据所有权 |
| --- | --- | --- |
| `H<=8192, rows==1` | `_dynamic_quant_single_row_kernel` | 单 program 完整拥有一行 |
| `H<=8192, 2<=rows<=48` | `_dynamic_quant_kernel` | 每个 program 完整拥有一行 |
| `H<=8192, rows>48, int8, H<=4096, rows==2*grid` | `_dynamic_quant_kernel_scale_merged_pair` | 每个 program 拥有相邻两行，量化结果立即写回，仅合并两个 scale store |
| `H<=8192, rows>48, int8, H>4096` | `_dynamic_quant_kernel_row_stride_keepdims` | core-bounded program 以 stride 拥有多行，归约保留一维 scale lane |
| `H<=8192, rows>48` 的其他合法输入 | `_dynamic_quant_kernel_row_stride` | core-bounded 动态 row-stride 通用路径 |
| `H>8192, H%4096==0` | `_dynamic_quant_loop_nomask_kernel` | 每行一个 program，两遍无 mask chunk loop |
| `H>8192` 且有尾块 | `_dynamic_quant_loop_kernel` | 每行一个 program，两遍带 mask chunk loop |

其中 `grid=min(VectorCoreCount, ceil(rows/2))`。Vector Core 数来自当前 NPU
的运行时属性，不使用固定 core 数或样例 shape 表。

### 极小值与转换语义

- 普通行使用 reciprocal multiply。
- reciprocal 为正无穷时，`H<8192` 的 exact owner 和大 H owner 使用
  `TINY_DIRECT`：在设备侧执行 `x/scale` 并按目标逻辑范围 clamp。
- `H==8192` 使用无动态分支的 `TINY_RENORM`：同时将 `x` 和分母按精确的
  `2^13` 因子重标定，避免超出 UB 预算。
- exact INT8 路径使用 `al.cast(..., overflow_mode="saturate")`；INT4 和通用
  大 H 路径的数学结果已由量化范围或 tiny clamp 约束。

## 优化策略

1. `H<=8192` 采用完整最后一维归约，不产生 GM 中间张量。
2. 多行输入根据实际 Vector Core 数限制 grid，每个 program 在 kernel 内处理
   多行，避免固定 grid 在不同设备上造成空转或过订阅。
3. 相邻两行 owner 不合并完整量化行，以控制 UB；只保留两个标量 scale，
   并用一次连续 store 写回。
4. 宽 hidden 的 INT8 owner 使用 keep-dims 归约，减少标量/shape 转换。
5. 动态 row-stride load 和整除的大 H chunk loop 使用
   `al.multibuffer(x,2)`；尾块显式 mask，保证越界安全。
6. 大 H 路径先归约最大值、再量化写出，两遍均在同一 solution-owned
   kernel 内完成，无额外 workspace 或 GM 中间量。

## 实现方法

生产实现位于 `kernel/dynamic_quant.py`。入口将 rank-2/rank-3 统一为
连续 `rows x H` 地址空间，scale 按 `x.shape[:-1]` 申请。所有 dispatch 条件
只使用 dtype、rank、shape、`dst_type` 和设备 Vector Core 数；不使用用例
标识、文件名、时序特征、观察到的输入分布或输出模式。

不支持的 rank、dtype、device、layout、非正维度、目标类型或 INT4 hidden 对齐会直接报错，不会切换到其他实现。

## 支持硬件

| 支持的芯片版本 | 支持状态 |
| --- | --- |
| Atlas A2 / Ascend 910C | 支持 |

## 约束限制

1. 输入必须是连续 NPU Tensor，rank 为 2 或 3。
2. 输入 dtype 仅为 `float16` 或 `bfloat16`。
3. 所有维度必须为正。
4. `dst_type` 仅为 `int8` 或 `int4`。
5. 逻辑 INT4 要求 `H` 能被 8 整除，输出不做 bit-pack。
6. 大 H 路径使用 4096 元素 chunk，chunk 数必须小于 Triton-Ascend block 上限 65536。

## 可维可测分析

### 精度判据

- 浮点 scale 使用同目录 `test_dynamic_quant_precision_l1.py` 的商用双标杆 L1：float64 CPU
  结果为高精度真值、float32 CPU 结果为同精度标杆、NPU scale 为实际值，
  比较 MARE/MERE/RMSE 误差比。
- 离散整数输出不套用浮点 L1。测试显式检查 INT8/INT4 合法值域，并要求
  相对“按真实行最大值缩放、clamp、最近整数取整”的数学结果最多相差一个
  整数步，以覆盖后端转换的合法舍入差异。
- 全零行额外要求 scale 与输出均逐元素精确为零。
- 测试启动时强制要求 torch_npu/NPU 可用；不允许 CPU fallback。

### 当前 public_v1 静态覆盖

`tests/test_dynamic_quant.py` 内的单一确定性主用例表
常量静态覆盖当前公开元数据组合：`S=1`、BF16、
`B={1,8,16,32,64}`、`H={3584,4096,5120,8192}`、
`dst_type={int8,int4}`，共 40 组。测试运行时不读取外部任务文件。

INT8 值域矩阵：

| B | H=3584 | H=4096 | H=5120 | H=8192 |
| --- | --- | --- | --- | --- |
| 1 | `[-0.01,0.01]` | `[-1,1]` | `[-8,8]` | `[-64,64]` |
| 8 | `[-0.125,0.125]` | `[-2,2]` | `[-16,16]` | `[-128,128]` |
| 16 | `[0,0]` | `[-4,4]` | `[-32,32]` | `[-256,256]` |
| 32 | `[-0.001,0.001]` | `[-8,2]` | `[-64,16]` | `[-512,512]` |
| 64 | `[-0.5,0.5]` | `[-16,16]` | `[-128,128]` | `[-1024,1024]` |

INT4 值域矩阵：

| B | H=3584 | H=4096 | H=5120 | H=8192 |
| --- | --- | --- | --- | --- |
| 1 | `[-0.01,0.01]` | `[-1,1]` | `[-8,8]` | `[-64,64]` |
| 8 | `[-0.001,0.001]` | `[-2,2]` | `[-16,4]` | `[-128,128]` |
| 16 | `[0,0]` | `[-4,4]` | `[-32,8]` | `[-256,256]` |
| 32 | `[-0.125,0.125]` | `[-8,8]` | `[-64,16]` | `[-512,512]` |
| 64 | `[-0.5,0.5]` | `[-16,16]` | `[-128,128]` | `[-1024,1024]` |

### Contract boundary 覆盖

独立的 `CONTRACT_BOUNDARY_CASES` 不冒充 public 覆盖，验证：

- rank-2/rank-3 与 fp16/bf16 组合；
- direct、相邻两行、keep-dims owner；
- 大 H 整除与尾块路径；
- BF16 最小 subnormal 在 `H=4096` 的 direct 路径与 `H=8192` 的 renorm
  路径；
- FP16 逻辑 INT4；
- INT4 hidden 非 8 对齐时 fail-loud。

测试中的 CPU 计算仅作为自包含精度真值/标杆，不进入生产 dispatch。
