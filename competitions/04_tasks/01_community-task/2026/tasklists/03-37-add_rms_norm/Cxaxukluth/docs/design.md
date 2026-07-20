# AddRmsNorm 算子设计文档

## 需求背景

Transformer 解码阶段通常连续执行 residual add 与 RMSNorm：

```text
z = x1 + x2
rstd = rsqrt(mean(z * z, axis=-1, keepdims=True) + epsilon)
y = z * rstd * gamma
xout = z
```

本实现将加法、平方和归约、归一化和三个输出写回融合到自有
Triton-Ascend 路径中。当前 PR 的契约只支持 `gamma=[H]`，每个逻辑行在
最后一维 `H` 上独立归一化；不支持与输入同 shape 的 full-rank gamma。

## 需求分析

- `x1`、`x2` 是连续的二维 `[M,H]` 或三维 `[B,S,H]` NPU Tensor。
- 输入 dtype 支持 `float16` 和 `bfloat16`，三个输入的 dtype 与 device 一致。
- `gamma` 必须是连续的一维 `[H]` Tensor。
- `y`、`xout` 保持输入 shape 与 dtype；`rstd` 为 `float32`，shape 是
  `x1.shape[:-1] + (1,)`。
- 加法、平方和、归一化和缩放均使用 fp32 中间计算。
- `epsilon` 必须为正数。

## 算子原型

```python
def add_rms_norm(
    x1: torch.Tensor,
    x2: torch.Tensor,
    gamma: torch.Tensor,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]
```

| 参数 | 类型 | dtype | shape / 语义 |
| --- | --- | --- | --- |
| `x1` | 输入 | fp16/bf16 | `[M,H]` 或 `[B,S,H]` |
| `x2` | 输入 | 与 `x1` 相同 | shape、device 与 `x1` 相同 |
| `gamma` | 输入 | 与 `x1` 相同 | `[H]` |
| `epsilon` | 属性 | float | 正数标量，默认 `1e-6` |
| `y` | 输出 | 与 `x1` 相同 | 与 `x1` 同 shape |
| `rstd` | 输出 | fp32 | `x1.shape[:-1] + (1,)` |
| `xout` | 输出 | 与 `x1` 相同 | 与 `x1` 同 shape，值为 `x1+x2` |

设输入共有 `R=numel/H` 个连续逻辑行：

```text
rstd[r] = 1 / sqrt(sum_h(z[r,h]^2) / H + epsilon)
y[r,h] = z[r,h] * rstd[r] * gamma[h]
```

## 算子设计

Python 入口仅校验契约、申请输出或 workspace，并按运行时行数和 hidden
size 选择同后端 kernel。二维和三维输入都展平成 `R` 个连续 `[H]` 行，rank
本身不作为性能分桶条件。

`R` 只用于 launch grid 和输出/workspace 尺寸，不作为 Triton kernel 的
`tl.constexpr` 参数；因此在 `H` 不变时，batch 或 sequence length 变化不会仅因
行数不同生成新的编译变体。`H` 保留为编译期参数，因为它直接决定归约
宽度、地址步长和 hidden 分块；同一 `H` 的后续调用复用 Triton 编译缓存。

| 运行时条件 | 实现族 | 数据所有权 |
| --- | --- | --- |
| `H<=8192`，且 `R>=64` 或 `R>=32 && H<8192` | `_add_rms_norm_two_seq_kernel` | 一个 program 顺序拥有相邻两行并复用一次 gamma load；奇数尾行通过运行时 `R` mask 保护 |
| `H<=8192`，其余行数 | `_add_rms_norm_row_kernel` | 一个 program 完整拥有一行的 `y/rstd/xout` |
| `H>8192` | partial-sum + reduce-rstd + apply 三阶段 | 每行按 8192 hidden 元素分块，workspace 只保存 fp32 partial sum |

这三个分桶都由合法运行时元数据选择。full-rank gamma 的全局归约 kernel 和
dispatch 已删除；不保留框架或其他后端兼容路径。

## 优化策略

1. `H<=8192` 使用精确 `block_h=H`，避免 power-of-two padding 和无效 lane。
2. 大行集合使用 two-row owner，一次 gamma load 服务相邻两行，奇数尾行由 mask 保护；
   `R=32,H=8192` 保留 single-row 路径以保护容量边界。
3. `H>8192` 只保存 `[R,ceil(H/8192)]` 的 fp32 partial sum，不物化全尺寸
   fp32 中间 Tensor。
4. `TRITON_ALL_BLOCKS_PARALLEL=1` 用于独立行/分块 program；所有输出区域
   互不重叠，不需要跨 program 原子或 barrier。
5. dispatch 仅依赖 rank、dtype、`gamma` shape、`R`、`H` 和后端容量，不依赖
   样例编号、输入值或输出模式。

## 实现方法

生产入口依次执行：

1. 校验 rank、dtype、shape、device、contiguous 和正 `epsilon`。
2. 要求 `gamma.shape == (H,)`；full-rank gamma 直接报错。
3. 申请 `y`、逐行 fp32 `rstd` 和 `xout`。
4. `H<=8192` 时选择 single-row 或 two-row fused kernel。
5. `H>8192` 时申请 partial workspace，依次执行平方和、`rstd` 归约和输出应用。
6. 返回 `(y, rstd, xout)`。

生产路径不调用 PyTorch/torch_npu whole-op、CPU/reference、CANN/vendor
AddRmsNorm、自定义外部算子或其他仓库代码。PyTorch 仅用于元数据校验、输出
与 workspace 申请和 Triton launch。

## 支持硬件

| 芯片 | 支持情况 |
| --- | --- |
| Ascend 910C | 支持 |

## 约束限制

1. 输入仅支持 rank-2/rank-3 contiguous NPU Tensor。
2. 输入 dtype 仅支持 `float16` 和 `bfloat16`。
3. `gamma` 仅支持 `[H]`；与输入同 shape 或其他广播形式均明确报错。
4. `H` 和 `epsilon` 必须为正。
5. 大 hidden 路径的 `next_power_of_2(chunk_count)` 不得超过 8192；超过后端
   实现能力时明确报错，不转入框架或其他后端。

## 可维可测分析

测试完全使用仓库内代码和确定性生成输入，不读取外部工作区、任务文件或基准
产物。测试显式要求 `torch_npu` 和可见 NPU，不可用时直接失败。

`test_add_rms_norm.py` 包含 20 组 `[H]` 主流形状，覆盖
`B={1,8,16,32,64}`、`S=1`、`H={3584,4096,5120,8192}`，并使用小幅、常规、
大有限值、零 residual 和完全抵消五类确定性输入。额外边界覆盖 rank-2、fp16、
two-row 奇数尾行和 `H=12288` 大 hidden 分块路径，同时验证 full-rank gamma 会被明确拒绝。

精度采用仓库共享的商用双标杆 L1 校验：量化输入的 fp64 CPU 真值、fp32
同精度 CPU 标杆和 NPU Triton 实际值共同参与 MARE、MERE、RMSE 误差比判断。
三个输出分别按 `(输入 dtype, fp32, 输入 dtype)` 校验。

新增 kernel 或 dispatch 条件时，应补充对应的确定性双标杆用例，并保持生产
文件不包含测试 reference、外部结果依赖或 whole-op fallback。
