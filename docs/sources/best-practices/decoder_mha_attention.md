# decoder_mha_attention.py 开发优化指导

## 简介
`decoder_mha_attention` 来源于 decode 阶段的 memory-efficient attention 实现，当前适配的是 page size = 1 的 MHA 场景。算子位于 `src/triton_ascend_kernels/attention/decoder_mha_attention.py`，对外接口为 `decode_attention_fwd`。

这个算子的优化重点，不是普通矩阵乘本身，而是 **如何高效读取 KV cache**。在 Ascend NPU 上，如果 KV 读取方式不合适，很容易出现并行度不足、搬运效率低、stage2 开销过大等问题。

## 算子在做什么
该算子完成单 token decode attention，输入输出可简化理解为：

```python
def decode_attention_fwd(
    q,              # [batch, head_num, head_dim]
    k_buffer,       # [total_tokens, head_num, head_dim]
    v_buffer,       # [total_tokens, head_num, head_dim_v]
    o,              # [batch, head_num, head_dim_v]
    kv_indptr,      # [batch + 1]，每个 batch 在 kv_indices 中的起止位置
    kv_indices,     # [total_tokens]，每个历史 token 在 KV cache 中的物理位置
    attn_logits,    # [batch, head_num, max_kv_splits, head_dim_v]
    attn_lse,       # [batch, head_num, max_kv_splits]
    num_kv_splits,  # [batch]，每个 batch 实际使用的 KV split 数
    max_kv_splits,
    sm_scale,
    logit_cap=0.0,
    sinks=None,
    xai_temperature_len=-1,
):
    ...
```

整体分成两个阶段：

1. `stage1`：按 `(batch, head, split)` 并行处理，每个 program 负责一段 KV。
2. `stage2`：把多个 split 的局部结果合并，得到最终输出。

## 优化点分析

### 1. BLOCK_N 与 UB 容量
当前 `_decode_att_m_fwd` 中 `BLOCK = 64`。以 `bf16`、`Lk = Lv = 128` 为例，单次 KV tile 大致需要：

```text
K tile: BLOCK_N * BLOCK_DMODEL * 2B
V tile: BLOCK_N * BLOCK_DV * 2B
qk/p:   BLOCK_N * 4B
acc:    BLOCK_DV * 4B
```

`BLOCK_N = 64` 在 `D = 128` 场景下通常比较稳妥。若扩展到更大的 head dim，例如 `D = 256` 或 `D = 512`，需要优先评估 UB 压力。遇到 `ub overflow` 时，优先按以下顺序处理：

1. 将 `BLOCK_N` 从 64 降到 32。
2. 保持 `BLOCK_N` 不变，但将 `BLOCK_DMODEL` 或 `BLOCK_DV` 拆成多段处理，避免同时驻留过大的 K/V tile。
3. 检查是否新增了额外二维临时 tensor，尤其是 `[BLOCK_N, BLOCK_D]` 形状的中间结果。

对于 decode attention，`BLOCK_N` 过小会增加循环次数和 `index_select` 调用次数，过大则可能降低 UB 可容纳度并影响多缓冲效果。建议每次只改一个参数，再观察变化。

### 2. `index_select_simd` 使用约束
`index_select_simd` 适合“外层离散、尾轴连续”的读取。为了让它稳定发挥作用，需要保持以下约束：

- `K_Buffer` 和 `V_Buffer` 的最后一维是连续 head dim。
- `indices` 为一维 int 索引，表示展平后的 `token * head_num + head`。
- `src_shape` 使用展平二维形态 `(total_tokens * head_num, head_dim)`。
- `read_shape=(-1, BLOCK_DMODEL)` 或 `(-1, BLOCK_DV)`，第 0 维由 `index` 决定，第 1 维连续读取。

不建议在该算子中回退到如下写法：

```python
tl.load(K_Buffer + kv_loc[:, None] * stride_token + cur_head * stride_head + offs_d[None, :])
```

这类写法在 NPU 上很容易把连续尾轴的收益打散。除非目标后端已经能自动把该模式识别成高效 index select，否则应保留当前“展平 + `index_select_simd`”的实现。

### 3. 分核与 split 数量
`stage1` 的 grid 为：

```python
grid = (batch, head_num, max_kv_splits)
```

`stage2` 的 grid 为：

```python
grid = (batch, head_num)
```

调参时可以按以下经验判断：

- 小 batch、小 head、长 seq：适当增大 `num_kv_splits`，让 stage1 并行度覆盖更多 vector core。
- 大 batch 或多 head：降低 `num_kv_splits`，减少 stage2 开销和中间 buffer 写回。
- 短 seq：如果 `num_kv_splits == 1` 已经满足并行度，可以考虑增加 fast path，直接在 stage1 写最终 `o`，跳过 stage2。

建议在 Python 封装层根据 `batch`、`head_num`、`seq_len` 和设备 vector core 数动态选择 `num_kv_splits`，而不是固定所有 case 都使用相同 split 数。一个简单起点是：

```python
base_tasks = batch * head_num
target_tasks = num_vectorcore
num_kv_splits = max(1, min(max_kv_splits, triton.cdiv(target_tasks, base_tasks)))
```

## 开发者检查清单

- `BLOCK_N` 调整后，是否同步关注了 UB 压力
- 是否仍然保持“第 0 维离散、最后一维连续”的 KV 读取模式
- `num_kv_splits` 是否真的补足了并行度，而不是只增加了 stage2 开销
