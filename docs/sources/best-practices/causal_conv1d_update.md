# causal_conv1d_update.py高性能优化开发者指导

## 简介
`causal_conv1d_update`来源于SSM/卷积混合架构（如Mamba、Jamba）decode阶段的causal conv1d state更新与卷积计算，当前适配的是无循环缓冲、无投机解码（`num_accepted_tokens=None`）的常规decode/多token预测场景，支持连续批处理（`conv_state_indices`）与padding槽位跳过。算子位于`src/triton_ascend_kernels/conv/causal_conv1d_update.py`，对外接口为`causal_conv1d_update`，内部仅包含一个kernel `_causal_conv1d_update_kernel_no_cache_len_no_mtp`，GPU算子位于https://github.com/Ascend/triton-ascend-ops/blob/main/tutorial/best_practice/003-fused-cat-slice-conv1d.py，算子kernel名为'_causal_conv1d_update_kernel_gpu'。

该算子的核心性能瓶颈来自conv_state的逐列离散load与逐token展开的标量乘累加链。GPU Triton实现为了通用性，按`(batch, dim/BLOCK_N)`二维分核，每次load/store携带边界mask，对conv_state按列逐个读取、再在token维手写滑窗累加。这种写法在Ascend NPU上容易把连续通道维打散成低效的标量搬运，且大量谓词mask会增加控制流开销。当前实现通过大块向量化load、按`align_val=16`分块转置、以及Triton原生`tl.insert_slice/extract_slice`把state拼接/切片变成连续区段搬运，是该算子的主要NPU亲和优化点。

## 算子功能
该算子完成单token或多token的conv state滚动更新与causal conv1d计算，输入和输出简化如下：

```python
def causal_conv1d_update(
    x,                        # [batch, dim] 或 [batch, dim, seqlen]，新输入token
    conv_state,               # [num_cache_lines, dim, state_len]，state_len >= width - 1
    weight,                   # [dim, width]
    bias=None,                # [dim]
    activation=None,          # bool 或 None / "silu" / "swish"
    conv_state_indices=None,  # 连续批处理时选择实际的cache line
    num_accepted_tokens=None, # 投机解码(MTP)场景，当前未实现
    pad_slot_id=PAD_SLOT_ID,  # 连续批处理中需跳过的padding槽位
    validate_data=False,
):
    ...
    # 返回 out，形状与输入x一致；state更新直接写回 conv_state（in-place）
```

整体流程为单kernel，内部按batch分核，每个program串行处理该batch上所有通道：

1. `_causal_conv1d_update_kernel_no_cache_len_no_mtp`：grid为`(batch, 1, 1)`，每个program处理一个batch。kernel内部按`DIM_BLOCK`遍历`dim`维，每个`doffs`分块内完成"load conv_state/x/weight → 分块转置 → `insert_slice`拼接成x_new → `extract_slice`切出new_conv_state回写 → 卷积计算 → 写out"。

外层在`num_accepted_tokens is None`时直接启动该kernel，否则抛出`NotImplementedError`：

```python
if num_accepted_tokens is None:
    DIM_BLOCK = dim & -dim
    DIM_BLOCK_THD = 2048 if DIM_BLOCK <= 2048 else 1024
    while DIM_BLOCK > DIM_BLOCK_THD:
        DIM_BLOCK = DIM_BLOCK // 2
    _causal_conv1d_update_kernel_no_cache_len_no_mtp[(batch, 1, 1)](...)
else:
    raise NotImplementedError("Currently only support num_accepted_tokens is None")
```

## 差异点详解

### 1. 分核策略与grid形态
标准GPU实现（vLLM/Tri Dao）为了把通道维也并行起来，采用二维grid，每个program只处理`BLOCK_N`（典型128）个通道：

```diff
- def grid(META):
-     return (batch, triton.cdiv(dim, META["BLOCK_N"]))  # BLOCK_N = 128
```

这导致program数量为`batch * (dim/BLOCK_N)`，单program工作量小。NPU上AI Core数量少于GPU SM，过多小程序反而让launch与调度开销占比上升。当前实现改为只在batch维分核，通道维在program内串行循环：

```python
_causal_conv1d_update_kernel_no_cache_len_no_mtp[(batch, 1, 1)](
    ...,
    dim=dim,
    DIM_BLOCK=DIM_BLOCK,
    ...
)
```

kernel内部：

```python
pid = tl.program_id(0)
for doffs in range(0, dim, DIM_BLOCK):
    ...
```

这种设计的收益和代价：

- 收益：单program工作量更大，更贴合NPU"少量大program"的执行模型，减少grid调度开销。
- 代价：通道维不再提供并行度，需要靠`DIM_BLOCK`内的向量化吃满vector core，且要求`dim % DIM_BLOCK == 0`。

### 2. 大块向量化load消除mask
标准GPU实现读取conv_state时按列逐个load，且每次都带`mask`：

```diff
- conv_states_ptrs = prior_tokens  # [BLOCK_N]
- col0 = tl.load(conv_states_ptrs, mask=mask_w, other=0.0)
- if KERNEL_WIDTH >= 3:
-     col1 = tl.load(prior_tokens + 1 * stride_conv_state_tok, mask_w, 0.0)
- ...
```

这种逐列离散读取在NPU上容易被识别为低维离散访存。当前实现把`DIM_BLOCK * state_len`个元素一次性连续load，由于`dim`、`state_len`、`seq_len`、`width`均为`tl.constexpr`且约定`dim % DIM_BLOCK == 0`，可以完全去掉边界mask：

```python
conv_state = tl.load(
    conv_state_ptr
    + conv_batch_offs * conv_batch_stride
    + doffs * state_len
    + tl.arange(0, DIM_BLOCK * state_len)
)
x = tl.load(
    x_ptr + pid * x_batch_stride + doffs * seq_len + tl.arange(0, DIM_BLOCK * seq_len)
)
weight = tl.load(weight_ptr + doffs * width + tl.arange(0, DIM_BLOCK * width))
```

weight同样从逐列load（`w_col0/w_col1/...`）改为单次bulk load。这里的关键是把整块通道×时间连续读取，让GM到UB搬运走连续尾轴路径，同时省掉每个元素的谓词计算。

### 3. 按align_val=16分块转置
conv_state在显存中是`[dim, state_len]`（channel-major，通道为慢变维），但卷积reduce需要`[time, dim]`（time-major，时间为慢变维）才能`reshape(width, DIM_BLOCK)`后沿width轴求和。NPU上直接做整矩阵`[DIM_BLOCK, state_len] → [state_len, DIM_BLOCK]`转置会让数据脱离16元素对齐，性能下降。当前实现按`align_val=16`分块转置：

```python
sub_align_dim: tl.constexpr = DIM_BLOCK // align_val

conv_state_T = (
    conv_state.reshape(sub_align_dim, align_val * state_len)
    .trans()
    .reshape(align_val, state_len * sub_align_dim)
    .trans()
    .reshape(state_len * DIM_BLOCK,)
)
```

本质是把`[DIM_BLOCK, state_len]`拆成`[DIM_BLOCK/16, 16, state_len]`，对每个`[16, state_len]`小块独立转置成`[state_len, 16]`再拼接。`align_val=16`正好匹配昇腾vector unit一条指令处理16个元素的对齐宽度，保证转置前后数据始终16对齐。`x`和`weight`用同一套转置模式得到`x_T`、`weight_T`。

### 4. tl.insert_slice/extract_slice拼接与回写
标准GPU实现合并conv_state与新输入x、以及回写new_conv_state时，依赖带mask的`tl.where`和masked store：

```diff
- new_conv_state = tl.where(mask, conv_state, loaded_x)
- tl.store(conv_state_ptrs_target, new_conv_state, mask)
```

当前实现先构造一个全零的`x_new_T`（长度`cat_len * DIM_BLOCK`，`cat_len = state_len + seq_len`），再用Triton原生slice算子按连续区段拼接/切片：

```python
x_new_T = tl.full([cat_len * DIM_BLOCK], 0, x_ptr.dtype.element_ty)
# 把转置后的conv_state放到前state_len段
x_new_T = tl.insert_slice(
    x_new_T, conv_state_T,
    offsets=(0,), sizes=(state_len * DIM_BLOCK,), strides=(1,),
)
# 把转置后的x放到后seq_len段
x_new_T = tl.insert_slice(
    x_new_T, x_T,
    offsets=(state_len * DIM_BLOCK,), sizes=(seq_len * DIM_BLOCK,), strides=(1,),
)
# 从x_new_T尾部切出新的state_len段作为回写值
new_conv_state_T = tl.extract_slice(
    x_new_T, (seq_len * DIM_BLOCK,), (state_len * DIM_BLOCK,), (1,)
)
```

`insert_slice/extract_slice`按连续区间搬运，避免了`tl.where`带来的逐元素谓词选择。切出的`new_conv_state_T`再经过一次反向分块转置还原成channel-major后回写conv_state：

```python
new_conv_state = (
    new_conv_state_T.reshape(state_len * align_val, sub_align_dim)
    .trans()
    .reshape(sub_align_dim * state_len, align_val)
    .trans()
    .reshape(DIM_BLOCK * state_len,)
)
tl.store(conv_state_ptr + ... + tl.arange(0, DIM_BLOCK * state_len), new_conv_state)
```

### 5. width == cat_len的快速路径
当卷积窗口正好覆盖整段拼接数据（`width == cat_len = state_len + seq_len`，例如`state_len=3, seq_len=1, width=4`的常见decode场景）时，无需逐token循环，单次fused multiply + reshape + reduce即可出结果：

```python
cat_len: tl.constexpr = state_len + seq_len
if width == cat_len:
    result = (
        tl.sum((x_new_T.to(tl.float32) * weight_T).reshape(width, DIM_BLOCK), 0) + bias
    )
    if SILU_ACTIVATION:
        result = result / (1 + tl.exp(-result))
    tl.store(out_ptr + pid * out_batch_stride
             + (doffs + tl.arange(0, DIM_BLOCK)) * out_len, result)
else:
    for i in range(seq_len):
        x_conv_part = tl.extract_slice(
            x_new_T, ((conv_begin + i) * DIM_BLOCK), (width * DIM_BLOCK), (1,)
        ).to(tl.float32)
        result = tl.sum((x_conv_part * weight_T).reshape(width, DIM_BLOCK), 0) + bias
        ...
```

相比之下，标准GPU实现无论窗口是否铺满，都走`for idx_token in tl.static_range(seqlen)`的展开循环，并在循环体内手写`KERNEL_WIDTH`个MAC累加与寄存器滑窗（`col0=col1; col1=col2; ...`）。快速路径把这个常见情形压缩成一次reduce，避免循环和滑窗维护开销。

## 优化点分析

### 1. DIM_BLOCK动态选择与UB容量
不同于固定`BLOCK_N`的GPU实现，当前`DIM_BLOCK`根据`dim`动态选取，选取`dim`的最大2的幂因子（`dim & -dim`），再按阈值收敛：

```python
DIM_BLOCK = dim & -dim                       # dim的最大2的幂因子
DIM_BLOCK_THD = 2048 if DIM_BLOCK <= 2048 else 1024
while DIM_BLOCK > DIM_BLOCK_THD:
    DIM_BLOCK = DIM_BLOCK // 2
```

典型取值：

```text
dim=2048        → DIM_BLOCK=2048   (2的幂因子=2048, 阈值2048, 不折半)
dim=4096        → DIM_BLOCK=1024   (2的幂因子=4096, 阈值1024, 折半到1024)
dim=8192        → DIM_BLOCK=1024   (2的幂因子=8192, 阈值1024, 折半到1024)
dim=2048+16=2064→ DIM_BLOCK=16     (2的幂因子=16,   阈值2048, 不折半)
```

设计意图有二：

- `dim & -dim`保证`dim % DIM_BLOCK == 0`恒成立，使`for doffs in range(0, dim, DIM_BLOCK)`无尾块，整段零mask。
- 大`dim`（≥4096的2的幂）时把上限收到1024而不是2048，是为了控制单分块的UB占用与转置中间态大小。

以`bf16`、`state_len=3`、`seq_len=1`、`width=4`为例，单个`doffs`分块在UB中大致需要同时驻留：

```text
conv_state:       DIM_BLOCK * state_len * 2B  (load + 转置中间态)
x:                DIM_BLOCK * seq_len   * 2B
x_new_T:          cat_len   * DIM_BLOCK * 2B
weight:           DIM_BLOCK * width     * 2B
new_conv_state:   state_len * DIM_BLOCK * 2B  (回写前)
result(acc):      DIM_BLOCK * 4B              (float32累加)
```

`DIM_BLOCK = 2048`在`state_len`较小（3~5）时UB压力可控。若后续扩展到更大的`state_len`或同时处理多token（`seq_len`增大），需要优先评估UB压力。遇到`ub overflow`时，优先按以下顺序处理：

1. 调低`DIM_BLOCK_THD`上限（如把2048挡位降到1024），强制大`dim`走更小分块。
2. 检查`x_new_T`与`new_conv_state_T`能否复用同一缓冲区，避免额外占用一份。
3. 确认转置中间态（`reshape/trans`链）没有产生意外的大临时tensor。

注意当`dim`的2的幂因子很小时（如`dim=2064 → DIM_BLOCK=16`），`dim`维循环次数会显著增多（`2064/16=129`次），此时该kernel的性能会下降。建议结合benchmark确认非2的幂`dim`下的实际表现。

### 2. align_val对齐约束
分块转置依赖`align_val = 16`，需要保持以下约束：

- `DIM_BLOCK % align_val == 0`，否则`sub_align_dim = DIM_BLOCK // align_val`无法整除。
- 转置链`reshape(sub_align_dim, align_val * L).trans().reshape(align_val, L * sub_align_dim).trans()`中的`L`（`state_len`/`seq_len`/`width`）均为编译期常量。

### 3. USE_PAD_SLOT提前返回
连续批处理场景下`conv_state_indices`中可能存在padding槽位（值为`pad_slot_id`，默认-1），这些槽位不对应真实序列。当前实现用编译期分支在kernel入口提前返回，避免对padding槽位做无谓的load/compute/store：

```python
if IS_CONTINUOUS_BATCHING:
    conv_batch_offs = tl.load(conv_state_indices_ptr + pid)
else:
    conv_batch_offs = pid

if USE_PAD_SLOT:
    if conv_batch_offs == pad_slot_id:
        return  # padding槽位不处理
```

`USE_PAD_SLOT`本身是`tl.constexpr`（由`pad_slot_id is not None`决定），不需要该功能的场景会在编译期裁掉这段判断。需要注意：提前返回的program仍占用一个grid槽位，因此`batch`维的padding比例不宜过高，否则会出现空跑program拉低有效吞吐。

### 4. in-place输出与dtype处理
当前实现沿用vLLM策略，直接把`x`作为输出buffer（`out = x`），避免额外分配`o`张量；同时在kernel外做dtype对齐：

```python
original_x_dtype = x.dtype
x = x.to(conv_state.dtype)
...
out = x
# kernel 写回 out（即 x 自身）
return out.to(original_x_dtype)
```

这样conv计算在`conv_state.dtype`（通常bf16）下进行，最后再转回输入dtype，既复用buffer又保证精度语义。修改输出路径时注意保持in-place语义，否则会破坏调用方对`x`被覆写为`out`的预期。

## 开发者检查清单

- conv_state/x/weight读取保持大块bulk load，通道×时间维连续，不带边界mask。
- 分块转置保持`align_val = 16`对齐，`DIM_BLOCK % align_val == 0`。
- state拼接/回写使用`tl.insert_slice/extract_slice`，不退化为`tl.where`+masked store。
- `width == cat_len`快速路径保持命中，仅在多token且窗口未铺满时走逐token循环。
- 修改`DIM_BLOCK`选取逻辑后，确认`dim % DIM_BLOCK == 0`恒成立，并同步评估UB占用；关注非2的幂`dim`下的循环次数。
- 保持`out = x`的in-place输出与dtype往返语义（`x.to(conv_state.dtype)` → 计算 → `out.to(original_x_dtype)`）。
