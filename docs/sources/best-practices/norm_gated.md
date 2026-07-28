# norm_gated.py 开发优化指导

## 简介
`norm_gated` 来源于带门控分支的 LayerNorm / RMSNorm 实现，算子位于 `src/triton_ascend_kernels/norm/norm_gated.py`，对外接口为 `layer_norm_fwd`。

## 算子在做什么
该算子完成按 group 的 LayerNorm / RMSNorm，并可选融合 bias、门控分支 `z` 以及 `norm_before_gate` 路径。输入输出可简化理解为：

```python
def layer_norm_fwd(
    x,                 # [M, N]
    weight,            # [N]
    bias,              # [N] or None
    eps,
    z=None,            # [M, N] or None
    out=None,          # [M, N] or None
    group_size=None,
    norm_before_gate=True,
    is_rms_norm=False,
):
    ...
```

可以把它理解成：
- 先按 `group_size` 对每一行切成若干组
- 每组计算 LayerNorm 或 RMSNorm 所需统计量
- 再做归一化、乘权重、加 bias
- 如果有 `z`，再根据配置决定门控发生在归一化前还是后

## 已有优化写法分析

### 1. `grp_block_id` 循环写法：用 kernel 内部分块替代更大的 grid 展开
当前 kernel 没有把每个 group block 都直接展开成独立 program，而是在 program 内部保留了一层循环：

```python
for grp_block_id in range(0, iter_per_row):
    col_off = grp_block_id * BLOCK_N * group_size + tl.arange(
        0, BLOCK_N * group_size
    )
```

之所以这样写，是因为一行数据可能会被切成很多个 group。如果把这些 group block 全部直接映射到 grid 维度上，program 数量会继续膨胀，既可能带来 grid 规模问题，也会让 launch 侧的 block 切分更碎。

当前实现选择的方式是：
- grid 只按 `num_progs` 展开，见 `grid = (num_progs,)`
- 每个 program 在内部通过 `grp_block_id` 循环，分批处理一行上的多个 group block
- 每一轮只处理 `BLOCK_N * group_size` 这一段列范围

这样写主要是为了解决两个问题：
- **控制 grid 规模**：不把 `ngroups` 直接继续展开到 grid 上，避免 program 数量过多
- **控制单次 block 大小**：不一次处理整行所有 group，而是拆成多轮处理，避免单次列块过大带来的 UB 压力或 block 规模问题

所以，这里的优化写法可以概括为：
- 不是把 group 维工作量全部展开到 grid
- 而是通过 kernel 内循环做分块
- 这样写是为了同时缓解 grid 超限风险，以及单次 block / UB 过大的问题

### 2. group reshape 写法：把 group 归一化变成规则的按轴 reduce
当前 kernel 在读取一块输入后，会把数据重排成：

```python
x = x.reshape(BLOCK_M * BLOCK_N, group_size)
```

随后直接沿 `group_size` 这一维做统计：

```python
mean = tl.sum(x, axis=1) / group_size
var = tl.sum(xbar * xbar, axis=1) / group_size
```

之所以这样写，不是单纯为了代码简洁，而是因为这个算子本质上做的是 group 级归一化。把数据 reshape 成“每行对应一个 group”的规则形状后，mean、var、rstd 的计算都会变得直接，避免在更复杂的二维索引形态下做 scattered reduce。

当前这套写法的意义在于：
- 先把 group 的边界通过 reshape 固定下来
- 再把每个 group 的统计计算统一成按轴 reduce
- 这样既方便 LayerNorm 路径，也方便 RMSNorm 路径共用主体流程

所以，这里的优化写法可以概括为：
- 不是在原始 `[BLOCK_M, BLOCK_N * group_size]` 视图上直接做复杂统计
- 而是先 reshape 成规则 group 视图
- 这样写是为了让 group 归一化的 reduce 更直接，也更便于复用同一套 kernel 主体

### 3. 统计量同步落盘写法：一次遍历同时产出输出和 Mean/Rstd
当前 kernel 在同一次遍历中，不只计算最终输出 `Y`，还会同步写出统计量：

```python
tl.store(
    Mean + rstd_offsets,
    mean.reshape(BLOCK_M, BLOCK_N),
    mask=rstd_mask,
)
```

```python
tl.store(
    Rstd + rstd_offsets, rstd.reshape(BLOCK_M, BLOCK_N), mask=rstd_mask
)
```

而在入口函数中，也提前为这些结果分配了单独空间：

```python
mean = (
    torch.empty((num_norm_blk,), dtype=torch.float32, device=x.device)
    if not is_rms_norm
    else None
)
rstd = torch.empty((num_norm_blk,), dtype=torch.float32, device=x.device)
```

之所以这样写，是因为这个 kernel 的目标不只是“把归一化后的输出算出来”，还要把后续可能需要的统计量一起产出。与其额外再跑一遍 kernel 或在外部重算，不如在当前数据已经驻留时直接完成统计量写回。

当前这种写法的好处是：
- 输入只需按当前 tile 读取一次
- 统计量和输出共享同一轮计算过程
- LayerNorm 和 RMSNorm 可以通过是否保留 `mean` 做差异化裁剪

所以，这里的优化写法可以概括为：
- 不是先算输出、后续再单独补统计量
- 而是在一次遍历里同步完成输出和统计量生成
- 这样写是为了减少重复读取和重复计算

### 4. gated 融合位置写法：用同一 kernel 覆盖 gate-before-norm 和 gate-after-norm
当前 gated 分支没有拆成两套完全独立的 kernel，而是在同一 kernel 中保留两个插入位置。

一种是在归一化前：

```python
if HAS_Z and not NORM_BEFORE_GATE:
    z = tl.load(Z_base, mask=tot_mask, other=0.0).to(tl.float32)
    x *= z * tl.sigmoid(z)
```

另一种是在归一化后：

```python
if HAS_Z and NORM_BEFORE_GATE:
    z = tl.load(Z_base, mask=tot_mask, other=0.0).to(tl.float32)
    y *= z * tl.sigmoid(z)
```

之所以这样写，是因为这两个分支的差别不在“是否做 gate”，而在 gate 参与的是输入数据流还是输出数据流。前者会直接影响统计量计算，后者只影响最终输出。如果为了这点差异拆成两套 kernel，主体逻辑会大量重复。

当前实现选择在同一 kernel 中用编译期分支覆盖两种位置，目的就是：
- 保留两种语义
- 避免重复维护两套主体归一化流程
- 让不需要的路径在编译期被裁掉

所以，这里的优化写法可以概括为：
- 不是为 gate-before-norm 和 gate-after-norm 分别写两套 kernel
- 而是在同一数据流中保留两个门控插入点
- 这样写是为了兼顾功能完整性和实现复用，同时避免常见路径背上不必要的运行时负担
