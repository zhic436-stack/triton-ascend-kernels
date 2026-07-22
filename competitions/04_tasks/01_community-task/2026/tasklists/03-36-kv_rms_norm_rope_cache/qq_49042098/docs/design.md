# KvRmsNormRopeCache 算子设计文档

## 需求背景

解码阶段需要把新 token 的 key 与压缩 value 写入 KV cache。该算子在一次
Triton-Ascend launch 中完成 64 维 RoPE、512 维 RMSNorm 以及两路 cache
原地更新，避免生成中间 Tensor 或额外 cache-copy kernel。

当前接口遵循无可选 `v` 输入的 V1 契约。任务书中的模型 HeadNum/HiddenSize
是来源元数据，不是运行时 Tensor 的 `N/Dk/Dv`；运行时固定
`N=1, Dk=64, Dv=512, D=576`。

## 需求分析

输入 `kv` 的最后一维不是通用 `Dk+Dv` split，而是固定的
value-first 布局：

```text
value = kv[..., 0:512]
rope_raw = kv[..., 512:576]
rope_even = rope_raw[..., 0::2]
rope_odd  = rope_raw[..., 1::2]
```

RoPE 输入为 interleave even/odd 交错布局，输出 K cache 为 half layout：

```text
k_lo = rope_even * cos[..., 0:32] - rope_odd * sin[..., 0:32]
k_hi = rope_odd  * cos[..., 32:64] + rope_even * sin[..., 32:64]
k = concat(k_lo, k_hi)
```

value 部分按行执行 fp32 RMSNorm：

```text
variance = sum(value * value) / 512
ckv = value * rsqrt(variance + epsilon) * gamma
```

对每个 `index[b,s]`，`-1` 表示跳过；其他合法值必须满足
`0 <= index < Scache`，并写入完整的 K64 与 CKV512 cache 行。`Skv>1` 时按
`s` 递增顺序处理，因此重复 index 保持 last-write 语义。未命中的 cache 行
及 `Bcache>B` 的额外 batch 行保持原值。kernel 仍保留完整范围 mask 作为
内存安全防线，但这不会把其他越界值扩展为受支持的输入契约。

## 算子原型

```python
def kv_rms_norm_rope_cache(
    kv: torch.Tensor,
    gamma: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    index: torch.Tensor,
    kCacheRef: torch.Tensor,
    ckvCacheRef: torch.Tensor,
    epsilon: float = 1.0e-5,
    cache_mode: str = "Norm",
) -> tuple[torch.Tensor, torch.Tensor]
```

| 参数 | 角色 | dtype | shape / 取值 | 语义 |
| --- | --- | --- | --- | --- |
| `kv` | 输入 | bfloat16 | `[B,1,Skv,576]` | 前 512 lane 为 value，后 64 lane 为 interleave even/odd RoPE |
| `gamma` | 输入 | bfloat16 | `[512]` | RMSNorm 权重 |
| `cos` | 输入 | bfloat16 | `[B,1,1,64]` | half-layout cos 系数 |
| `sin` | 输入 | bfloat16 | `[B,1,1,64]` | half-layout sin 系数 |
| `index` | 输入 | int64 | `[B,Skv]` | cache 位置；`-1` 跳过，其余值须合法 |
| `kCacheRef` | 输入/输出 | bfloat16 | `[Bcache,1,Scache,64]` | K cache 原地更新 |
| `ckvCacheRef` | 输入/输出 | bfloat16 | `[Bcache,1,Scache,512]` | 压缩 value cache 原地更新 |
| `epsilon` | 属性 | float | `>0` | RMSNorm 数值稳定项 |
| `cache_mode` | 属性 | string | `"Norm"` | 当前 V1 模式 |

返回值与输入 `kCacheRef/ckvCacheRef` 是同一对 Tensor，不分配替代输出。

## 算子设计

### 数据所有权

实现根据运行时 NPU 的 Vector Core 数量 `V` 构造一维 grid。generic kernel
中的一个 program 拥有相邻的 `ROWS_PER_PROGRAM` 个 batch 行，并在每行内部
顺序处理全部 `Skv` token。最后一个不完整行组使用 `row_valid` 与安全源行，
再把行有效位与精确 INT64 index 范围条件合并；无效行和 `-1` sentinel 均
不写 cache，完整范围条件同时作为越界内存访问的防御性保护。

high-grid pair kernel 中每个 program 显式拥有 `b0=2*pid` 与 `b1=b0+1`。
两个行的输入 DAG 先建立，再交错执行 K store、fp32 reduction、独立 rsqrt 与
CKV store。两行不共享归约结果，也不改变 cache 行所有权。

### Dispatch 表

先计算：

```text
rows = ceil(B / V)
if Skv == 1 and rows == 1 and B > V/2: rows = 2
grid = ceil(B / rows)
tail = grid * rows != B
```

| 运行时条件 | 实现 | store / ownership |
| --- | --- | --- |
| `Skv==1, rows==2, !tail, grid>V/2` | `_update_high_grid_pair_kernel` | 每 program 两个完整行，两个 K32 store + Ckv512 store |
| 其余且 `grid<=V/2` | `_update_inplace_kernel` | generic 行组；用两个固定 `insert_slice` 组装 K64 后 merged store |
| 其余且 `grid>V/2` | `_update_inplace_kernel` | generic 行组/tail/multi-token；两个 K32 store 与 Ckv512 store |

`Skv==1` 的 generic 路径把 trailing 64 lane 一次连续加载后 reshape/split；
`Skv>1` 保留直接 stride-2 even/odd load，以维持 token 顺序与 last-write。
所有 dispatch 仅依赖运行时 shape、Vector Core 数量及由它们导出的 tail/grid
关系，不读取输入值、测试标签或 workload 身份。

## 优化策略

1. 单 launch 融合 RoPE、RMSNorm 和两路 cache store，消除中间 Tensor。
2. 以 Vector Core 数量限制一维 grid，每个 program 处理相邻完整 cache 行。
3. 小 grid 合并 K64 store，减少行级控制与写回；大 grid 保留两个连续 K32
   store，避免额外组装代价。
4. 高 grid、单 token、偶数无尾场景显式展开双行 DAG，提高两个独立 fp32
   reduction 的调度重叠；tail 与 multi-token 始终回到 generic kernel。
5. RMSNorm 和 RoPE 使用 fp32 计算，最终按接口写回 bfloat16。
6. `-1` sentinel 通过行级条件完全跳过写回；完整范围 mask 额外保护内存。

## 实现方法

Python 入口只承担三项职责：

1. 校验 BF16/INT64、NPU 同设备、contiguous、V1 shape、`epsilon` 和
   `cache_mode`；这些检查分别保护语义、寻址和 launch 安全。
2. 通过 `torch_npu.npu.npu_config.get_device_limit` 查询当前逻辑设备的
   Vector Core 数量，并按上表选择 solution-owned Triton kernel。
3. launch kernel 后原样返回输入 cache Tensor。

生产路径不调用 torch/torch_npu whole-op、CPU reference、vendor custom op、
golden、其他 backend 或外部 workspace。`torch_npu` 仅用于设备能力元数据；
所有算子计算都在本文件的 Triton-Ascend kernel 内完成。unsupported contract
直接抛错，不回退到其他实现。

## 支持硬件

| 硬件 | 状态 |
| --- | --- |
| Atlas A2 / Ascend 910-class 推理设备 | 支持 |

grid 和 pair 边界来自运行时 Vector Core 数量，不在生产代码中写死设备核数。

## 约束限制

1. `kv/gamma/cos/sin/kCacheRef/ckvCacheRef` 为 contiguous bfloat16 NPU Tensor。
2. `index` 为同设备 contiguous int64 Tensor。
3. V1 固定 `N=1,Dk=64,Dv=512,D=576`，不提供旧 generic `Dk/Dv` split。
4. `cos/sin=[B,1,1,64]`，`index=[B,Skv]`，两路 cache 的 `Scache` 相同且为正。
5. 两路 cache 的 batch 维均不小于 `B`；额外 batch 行保持不变。
6. `epsilon>0`，`cache_mode="Norm"`。
7. `B` 与 `Skv` 为正；index 仅支持 `-1` 或 `[0,Scache)` 内的合法位置。

## 可维可测分析

测试完全位于本仓库，使用确定性生成数据，不在运行时读取外部 task、case、
result、golden 或本地绝对路径。精度采用共享 commercial L1 双标杆：fp64 CPU
真值、同输入 BF16/fp32-compute CPU baseline 与 NPU 实际输出共同计算
MARE/MERE/RMSE 比值；NPU 不可用时直接失败，不允许 CPU fallback。

### 主合同静态元数据覆盖

测试中的 `DOCUMENTED_MAIN_CASES` 静态编码 20 组主合同 metadata。所有组固定
`N=1,Dk=64,Dv=512,Skv=1,Scache=8`、BF16/INT64 dtype、
`epsilon=1e-5, cache_mode="Norm"` 及合法 index `[0,7]`。B 与 range profile
按 canonical 组合分布如下；标签只描述 B/range 语义，不包含外部 case id：

| B | 静态 range profiles |
| --- | --- |
| 1 | zero-unit、small-positive、unit-signed、large-signed |
| 8 | extreme-signed、zero-unit、small-positive、unit-signed |
| 16 | large-signed、extreme-signed、zero-unit、small-positive |
| 32 | unit-signed、large-signed、extreme-signed、zero-unit |
| 64 | small-positive、unit-signed、large-signed、extreme-signed |

五类 range profile 精确覆盖 zero、small、unit、large、extreme 数值区间；每组
同时静态携带七个输入 shape、dtype、属性和值域。目标设备上，B≤32 覆盖
generic merged-store family，B=64 覆盖 high-grid pair family。

### 额外 contract boundaries

`CONTRACT_BOUNDARY_CASES` 仅补 public metadata 未覆盖的两个语义族：

| label 语义 | metadata | 证明目标 |
| --- | --- | --- |
| vector-core-plus-one odd tail | `B=V+1,Skv=1,Bcache=B+2`，混合合法 index 与 `-1` | generic split store、tail 安全、sentinel 跳过、额外 cache batch 保持 |
| multi-token duplicate last-write | `B=3,Skv=4`，重复合法 index 与 `-1` 混合 | ordered multi-token 与重复 index last-write |

每个 metadata 都校验两路 cache 的 commercial L1 精度以及返回对象/data_ptr 的
原地 alias。测试样本用于覆盖上述 contract family，不构成生产支持域的 shape
白名单。
