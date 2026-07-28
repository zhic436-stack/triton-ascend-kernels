# chunk_scaled_dot_kkt.py高性能优化开发者指导

## 简介
`chunk_scaled_dot_kkt`来源于flash-linear-attention（FLA）chunk算法族，用于gated delta-rule线性注意力（如GLA/RetNet类模型）前向中计算`beta * K * K^T`的逐chunk块。该算子是FLA前向链路的一环，其输出`A`（`[B, T, H, BT]`）会立即被`wy_fast`/`solve_tril`等下游kernel消费。NPU版算子位于`src/triton_ascend_kernels/attention/fla/chunk_scaled_dot_kkt.py`，对外接口为`chunk_scaled_dot_kkt_fwd`，kernel为`chunk_scaled_dot_kkt_fwd_kernel`。对照的GPU/vLLM基线位于https://github.com/vllm-project/vllm，路径为`vllm/model_executor/layers/fla/ops/chunk_scaled_dot_kkt.py`，kernel同名。

该算子的核心性能瓶颈来自`K @ K^T`的逐chunk矩阵乘与门控衰减的逐元素指数。vLLM基线采用`(NT, B*H)`二维分核、`@triton.autotune`在27组配置中搜索、并把`beta`缩放放进`K`循环内（每次`tl.dot`都对一个操作数做行缩放）。这种写法在小程序数量大、autotune预热开销、以及带缩放matmul等方面对Ascend NPU不够亲和。当前NPU实现改为只在chunk维分核（grid `(NT, 1)`）把`B*H`收敛进串行循环、用固定配置替代autotune、把`beta`代数等价地提到循环外（让`tl.dot`保持两个相同操作数的"干净"matmul）、用`safe_exp`做数值稳定门控、并去掉依赖`make_block_ptr` `boundary_check`即可覆盖的冗余边界mask，是该算子的主要NPU亲和优化点。

## 算子功能
该算子对每个长度为`BT`的chunk计算`[BT, BT]`块矩阵`A`，输入和输出简化如下：

```python
def chunk_scaled_dot_kkt_fwd(
    k,                # [B, T, Hg, K]，key
    beta,             # [B, T, H]，缩放系数
    g_cumsum=None,    # [B, T, H]，门控cumsum（gated场景）
    cu_seqlens=None,  # 变长的累积序列长度，None则等长
    chunk_size=64,    # BT，chunk长度
    output_dtype=torch.float32,
):
    ...
    # 返回 A: [B, T, H, BT]
    # 逐chunk内：A = lower_tri(beta[:, None] * sum_k(k @ k^T) * safe_exp(g_diff))
```

每个program处理一个chunk，计算流程为：

1. 加载`beta[BT]`。
2. 按`BK`分块累加`b_A += tl.dot(b_k, tl.trans(b_k))`，得到`[BT, BT]`的`K@K^T`（`beta`不参与此步）。
3. 若`USE_G`，乘以门控衰减`safe_exp(b_g[:, None] - b_g[None, :])`。
4. 按`beta`行缩放（`b_A *= b_beta[:, None]`，循环外一次性完成）。
5. 做严格下三角mask（行索引>列索引保留，其余置0），写回`A`对应的`[BT, BT]`块。

NPU版启动配置：

```python
chunk_scaled_dot_kkt_fwd_kernel[(NT, 1)](
    k=k,
    beta=torch.permute(beta, (2, 0, 1)).contiguous(),   # [B,T,H] -> [H,B,T]
    g_cumsum=torch.permute(g_cumsum, (2, 0, 1)).contiguous(),
    ...,
    BT=BT, BK=128,
    num_warps=8, num_stages=3, multibuffer=True,
)
```

## 差异点详解

### 1. 分核策略：(NT, B*H) 二维并行 → (NT, 1) + 串行 B*H 循环
vLLM基线把chunk维与`batch*head`维都并行起来，采用二维grid，每个program处理一个chunk、一个`(batch, head)`：

```diff
- # vLLM基线
- i_t, i_bh = tl.program_id(0), tl.program_id(1)
- i_b, i_h = i_bh // H, i_bh % H
- # 启动：chunk_scaled_dot_kkt_fwd_kernel[(NT, B * H)](...)
```

当前NPU实现改为只在chunk维分核，`program_id(1)`被捕获但未使用（grid第1维恒为1），`B*H`收敛进kernel内串行循环：

```python
# NPU版
i_t_i, _ = tl.program_id(0), tl.program_id(1)   # 第1维恒为0，未使用
bt_stride = B * T
for i_bh in range(B * H):
    i_b, i_h = i_bh // H, i_bh % H
    ...
# 启动：chunk_scaled_dot_kkt_fwd_kernel[(NT, 1)](...)
```

这种设计的收益和代价：

- 收益：program数量从`NT * B * H`降到`NT`，每个program的工作量更大，贴合NPU"少量大program"的执行模型，降低grid调度与launch开销。
- 代价：损失了`B*H`维并行度。当`NT`较小（短序列、单chunk）且`B*H`较大时，串行循环会成为瓶颈，此时反而不如二维grid。

### 2. beta从K循环内移到循环外（代数等价，运算更少、matmul更干净）
vLLM基线把`beta`行缩放放进`K`循环内，每次`tl.dot`都对左操作数做缩放，并对右操作数做dtype cast：

```diff
- # vLLM基线：beta在循环内
- for i_k in range(tl.cdiv(K, BK)):
-     b_k = tl.load(p_k, boundary_check=(0, 1))
-     b_kb = b_k * b_beta[:, None]                          # 每个K块都乘一次beta
-     b_A += tl.dot(b_kb, tl.trans(b_k).to(b_kb.dtype))     # 带缩放的matmul + dtype cast
```

利用`beta[:, None] * (k @ k^T) == (beta[:, None] * k) @ k^T`的行缩放可分配律，NPU版把`beta`提到循环外，让`tl.dot`保持两个相同操作数`b_k`的"干净"matmul：

```python
# NPU版：beta在循环外
for i_k in range(tl.cdiv(K, BK)):
    b_k = tl.load(p_k, boundary_check=(0, 1))
    b_A += tl.dot(b_k, tl.trans(b_k))      # 纯 k @ k^T，无缩放、无cast
b_A *= b_beta[:, None]                      # 循环外一次性缩放
```

收益有三层：

- 运算量：vLLM每个`K`块做`BT*BK`次beta乘法（共`BT*K`次），NPU只在循环外做`BT*BT`次。`K > BT`时NPU的beta乘法更少。
- 精度：vLLM的`b_kb`在`bf16`下计算（缩放发生在累加前），NPU的`b_A`累加完`float32`后再乘`beta`，缩放在`float32`下完成，精度更高。
- 硬件亲和：NPU版`tl.dot`两个操作数都是同一个`b_k`（仅转置），无逐元素缩放、无dtype cast，更利于Cube单元高效执行。

### 3. 去掉冗余的m_t边界mask，依赖make_block_ptr的boundary_check
vLLM基线维护绝对token索引`o_t = i_t*BT + arange`和边界mask `m_t = o_t < T`，并在写回前用复合mask同时处理因果与越界：

```diff
- # vLLM基线
- o_t = i_t * BT + tl.arange(0, BT)
- m_t = o_t < T
- ...
- m_A = (o_t[:, None] > o_t[None, :]) & (m_t[:, None] & m_t)
- b_A = tl.where(m_A, b_A, 0)
```

由于`k`/`beta`/`g`/`A`都通过`make_block_ptr` + `boundary_check`读取，越界元素已由block ptr置零：末尾不足`BT`的chunk里，越界行的`b_k`为0，导致`b_A`对应行与列自然为0。因此显式`m_t`是冗余的，NPU版直接删去，只保留相对索引的因果mask：

```python
# NPU版
o_t = tl.arange(0, BT)                       # 相对索引即可
o_t_fp32 = o_t.to(tl.float32)
...
b_A = tl.where(o_t_fp32[:, None] > o_t_fp32[None, :], b_A, 0)
```

收益：少一次`o_t < T`比较、少一次二维`m_t[:,None] & m_t`按位与、mask表达式更简单，控制流更干净。前提是所有相关load/store都走`make_block_ptr`的`boundary_check`（本kernel已满足）。

### 4. exp → safe_exp 数值稳定
vLLM基线用`from .op import exp`（实际是`tl.exp`或`fast_expf`），对门控差值直接取指数，无上溢保护：

```diff
- # vLLM基线
- from .op import exp        # = tl.exp 或 fast_expf
- b_A = b_A * exp(b_g_diff)
```

门控差值`b_g[i] - b_g[j]`可能为正（相邻位置`g_cumsum`之差），直接`exp`会向上溢出。NPU版改用`safe_exp`，把正输入钳到`-inf`（结果为0）：

```python
# NPU版（utils.py）
@triton.jit
def safe_exp(x):
    return tl.exp(tl.where(x <= 0, x, float("-inf")))

# kernel内
b_A *= safe_exp(b_g_diff)
```

`tl.where`是一条谓词选择，映射到NPU vector指令直接。该改动既提供门控衰减，又避免正指数上溢，在gated路径上更稳健。

### 5. beta/g内存布局：[B,T,H] stride访问 → 预permute成[H,B,T]连续访问
vLLM基线直接以`[B, T, H]`布局访问`beta`/`g`，沿`T`维的block ptr stride为`H`（非单位步长，跨`H`采集）：

```diff
- # vLLM基线：beta为 [B,T,H]，stride=(H,)
- p_beta = tl.make_block_ptr(beta + bos * H + i_h, (T,), (H,), (i_t*BT,), (BT,), (0,))
```

NPU版在host端预先把`beta`/`g_cumsum`转成`[H, B, T]`连续布局，沿`T`维的block ptr stride为1（单位步长，连续搬运）：

```python
# NPU版：beta预先 permute(2,0,1).contiguous() 成 [H,B,T]，stride=(1,)
bt_stride = B * T
p_beta = tl.make_block_ptr(beta + i_h * bt_stride + bos, (T,), (1,), (i_t*BT,), (BT,), (0,))
```

收益：`beta`/`g`的`[BT]`块读取从跨步`H`的非连续采集变成单位步长连续读取，更利于vector单元批量搬运。代价：每次调用在host端多一次`permute + contiguous`的GM拷贝（见"优化点分析4"）。

## 优化点分析

### 1. 固定配置替代autotune
vLLM基线用`@triton.autotune`在27组配置中搜索（`BK∈{32,64,128}` × `num_warps∈{2,4,8}` × `num_stages∈{2,3,4}`），`key=["H","K","BT","IS_VARLEN"]`：

```diff
- # vLLM基线
- @triton.autotune(
-     configs=[triton.Config({"BK": BK}, num_warps=nw, num_stages=ns)
-              for BK in [32, 64, 128] for nw in [2,4,8] for ns in [2,3,4]],
-     key=["H", "K", "BT", "IS_VARLEN"],
- )
```

NPU版去掉autotune，固定`BK=128, num_warps=8, num_stages=3, multibuffer=True`：

```python
# NPU版
chunk_scaled_dot_kkt_fwd_kernel[(NT, 1)](..., BK=128,
    num_warps=8, num_stages=3, multibuffer=True)
```

收益与代价：

- 收益：免去autotune的预热/ profiling开销（首若干次调用要跑遍所有配置计时）；固定配置对目标NPU型号离线调优后即可稳定使用。
- 代价：不再随`H/K/BT/IS_VARLEN`自适应。若实际shape跨度大，单组固定配置未必全局最优。

`multibuffer=True`是NPU侧的软件流水开关（类比GPU侧`num_stages`的作用），把下一个`K`块的GM→UB load与当前块的`tl.dot`重叠，掩盖load时延。建议在固定配置前先用代表性shape做一轮离线扫描，确认`BK=128/num_warps=8/num_stages=3`确实是该型号的最优档位。

### 2. make_block_ptr承担边界处理
本kernel所有`k`/`beta`/`g_cumsum`/`A`的读写都用`make_block_ptr` + `boundary_check`：

```python
p_k = tl.make_block_ptr(
    k + (bos * Hg + i_h // (H // Hg)) * K,
    (T, K), (Hg * K, 1),        # shape, strides
    (i_t * BT, i_k * BK),        # block offset
    (BT, BK), (1, 0),            # block shape, order
)
b_k = tl.load(p_k, boundary_check=(0, 1))
```

这是差异点3能够删除`m_t`的前提：`boundary_check`让越界元素置零，末尾不足`BT`的chunk由block ptr自动兜底，无需显式mask。`order=(1, 0)`保证块内以`K`/`BT`方向连续。需要注意：

- `k`最后一维（`K`方向）、`A`最后一维（`BT`方向）必须连续，否则`order=(1,0)`的连续假设失效。
- `boundary_check`只声明真正可能越界的维（序列末尾chunk的`T`维、`K`不足整块的`K`维），常态路径零mask。
- `i_h // (H // Hg)`正确反映GQA/MHA的head-group映射，否则会读到错误的key head。

### 3. BT/BK与UB容量
当前`BT = chunk_size`（默认64），`BK = 128`。单program内同时驻留的主要UB tensor：

```text
b_k:        BT * BK * 2B         (bf16，每个K块)
b_A:        BT * BT * 4B         (float32累加器)
b_g_diff:   BT * BT * 4B         (USE_G时的门控差)
b_beta/b_g: BT * 2B
safe_exp临时: BT * BT * 4B
```

以`BT=64, BK=128`为例，`b_A`与`b_g_diff`各`64*64*4B = 16KB`，`b_k` `64*128*2B = 16KB`，`USE_G`下单program UB占用约几十KB量级，余量较充裕。

调参建议：

- `BT`受chunk语义约束：下游`wy_fast`/`solve_tril`按`BT`切片消费`A`，改动`BT`需同步整个FLA链路。
- `BK`当前固定128。`K`较大时循环次数增多，可在UB余量允许时增大`BK`减少循环。
- 若出现`ub overflow`，优先降`BK`或检查是否新增了`[BT, BT]`量级临时tensor。

### 4. host端permute+contiguous的代价
差异点5把`beta`/`g_cumsum`预permute成`[H, B, T]`连续布局，每次调用引入一次GM拷贝：

```python
beta=torch.permute(beta, (2, 0, 1)).contiguous(),
g_cumsum=torch.permute(g_cumsum, (2, 0, 1)).contiguous(),
```

收益是kernel内单位步长连续访存，代价是这次拷贝。小shape下该拷贝可能成为不可忽略的开销。

## 开发者检查清单

- `k/beta/g_cumsum/A`读写保持`make_block_ptr` + `boundary_check`，不退化为裸ptr+mask。
- `K@K^T`保持分块累加 + `tl.trans`内联转置，`beta`在循环外一次性缩放（不在`tl.dot`操作数上做逐元素缩放）。
- 累加在`float32`下进行，`beta`缩放也在`float32`下完成，最后再转`output_dtype`。
- 门控路径使用`safe_exp`，不直接`exp(g_diff)`。
- 边界处理依赖`make_block_ptr`的`boundary_check`，不重新引入冗余的`m_t`边界mask；新增load/store若不走block ptr需自行补边界。
- 因果mask用相对`tl.arange`编译期比较，放在`beta`缩放与门控衰减之后。
