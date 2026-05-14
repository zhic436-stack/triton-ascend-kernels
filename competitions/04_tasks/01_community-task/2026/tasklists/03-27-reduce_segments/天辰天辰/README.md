# reduce_segments

[📄 查看源码](../../../src/triton_ascend_kernels/attention/reduce_segments.py)

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     √    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品</term>    |     ×    |
|  <term>Atlas 训练系列产品</term>    |     ×    |

## 功能说明

- 接口功能：将分段（segment）计算的注意力输出进行归约合并，得到最终的注意力输出结果。在分段注意力计算中，KV序列被划分为多个段，每段独立计算注意力并产生局部结果（包括局部最大值、局部指数和、局部加权输出）。`reduce_segments` 算子负责将这些分段结果合并为全局一致的输出，其数学本质是 **Online Softmax 的跨段归约**。
- 计算公式：

  $$
  \begin{aligned}
  m_{global} &= \max_s(m_s) \\
  l'_s &= l_s \cdot e^{m_s - m_{global}} \\
  L &= \sum_s l'_s \\
  o'_s &= o_s \cdot e^{m_s - m_{global}} \\
  O &= \frac{\sum_s o'_s}{L}
  \end{aligned}
  $$

  其中：
  - $m_s$：第 $s$ 段的局部最大值
  - $l_s$：第 $s$ 段的局部指数和
  - $o_s$：第 $s$ 段的局部加权输出
  - $m_{global}$：全局最大值
  - $L$：全局指数和
  - $O$：最终输出

  当 $L = 0$ 时（空序列），输出为 $0$。

## 函数原型

```python
def reduce_segments_fwd(
    output: torch.Tensor,
    segm_output: torch.Tensor,
    segm_max: torch.Tensor,
    segm_expsum: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_len: torch.Tensor,
    num_seqs: int,
    num_query_heads: int,
    head_size: int,
    tile_size: int,
    block_q: int,
    num_segments_per_seq: int,
    use_fp8: bool = False,
    out_scale_inv: torch.Tensor = None,
    block_table_stride: int = 0
) -> None:
```

## 参数说明

<table style="undefined;table-layout: fixed; width: 953px"><colgroup>
<col style="width: 173px">
<col style="width: 112px">
<col style="width: 668px">
</colgroup>
<thead>
  <tr>
    <th>参数名</th>
    <th>输入/输出</th>
    <th>描述</th>
  </tr></thead>
<tbody>
  <tr>
    <td>output</td>
    <td>输出</td>
    <td>最终注意力输出张量，形状为 <code>[num_tokens, num_query_heads, head_size]</code></td>
  </tr>
  <tr>
    <td>segm_output</td>
    <td>输入</td>
    <td>各段注意力加权输出，形状为 <code>[num_tokens, num_query_heads, max_num_segments, head_size_padded]</code></td>
  </tr>
  <tr>
    <td>segm_max</td>
    <td>输入</td>
    <td>各段注意力最大值，形状为 <code>[num_tokens, num_query_heads, max_num_segments]</code>，数据类型为 fp32</td>
  </tr>
  <tr>
    <td>segm_expsum</td>
    <td>输入</td>
    <td>各段注意力指数和，形状为 <code>[num_tokens, num_query_heads, max_num_segments]</code>，数据类型为 fp32</td>
  </tr>
  <tr>
    <td>seq_lens</td>
    <td>输入</td>
    <td>各序列的实际长度，形状为 <code>[num_seqs]</code>，数据类型为 int32</td>
  </tr>
  <tr>
    <td>query_start_len</td>
    <td>输入</td>
    <td>各序列 query token 起始位置的前缀和，形状为 <code>[num_seqs+1]</code>，数据类型为 int32</td>
  </tr>
  <tr>
    <td>num_seqs</td>
    <td>属性</td>
    <td>批次中序列数量</td>
  </tr>
  <tr>
    <td>num_query_heads</td>
    <td>属性</td>
    <td>query 头数</td>
  </tr>
  <tr>
    <td>head_size</td>
    <td>属性</td>
    <td>注意力头维度（必须为 2 的幂）</td>
  </tr>
  <tr>
    <td>tile_size</td>
    <td>属性</td>
    <td>KV 分块大小</td>
  </tr>
  <tr>
    <td>block_q</td>
    <td>属性</td>
    <td>query 分块大小（1 表示解码模式）</td>
  </tr>
  <tr>
    <td>num_segments_per_seq</td>
    <td>属性</td>
    <td>每序列最大段数</td>
  </tr>
  <tr>
    <td>use_fp8</td>
    <td>属性</td>
    <td>是否启用 FP8 量化输出，默认为 False</td>
  </tr>
  <tr>
    <td>out_scale_inv</td>
    <td>输入</td>
    <td>FP8 输出缩放因子倒数，仅当 use_fp8=True 时使用</td>
  </tr>
  <tr>
    <td>block_table_stride</td>
    <td>属性</td>
    <td>block table 的 stride（当前未使用），默认为 0</td>
  </tr>
</tbody>
</table>

## 约束说明

- **head_size 约束**：必须为 2 的幂次方，用于 Triton kernel 中 `tl.arange` 对齐要求
- **数据类型约束**：
  - `segm_output`、`output` 支持 fp16/fp32/bf16
  - `segm_max`、`segm_expsum` 必须为 fp32（Online Softmax 中间结果需高精度）
  - `seq_lens`、`query_start_len` 必须为 int32
- **形状约束**：
  - `head_size_padded = triton.next_power_of_2(head_size)`
  - `segm_output` 的最后一维为 `head_size_padded`（对齐后）
  - `num_segments_per_seq` 为编译期常量
- **内存约束**：输入 tensor 需为连续内存
- **序列约束**：`num_seqs >= 1`，各 `seq_lens` 元素 > 0

- 各平台支持数据类型说明：
  - <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>、<term>Ascend 950PR/Ascend 950DT</term>：
    | `output`数据类型 | `segm_output`数据类型 | `segm_max`数据类型 | `segm_expsum`数据类型 |
    | -------- | -------- | -------- | -------- |
    | fp16 | fp16 | fp32 | fp32 |
    | fp32 | fp32 | fp32 | fp32 |
    | bf16 | bf16 | fp32 | fp32 |

## 调用示例

```python
def _reduce_segments(num_seqs, num_query_heads, head_size, num_segments_per_seq, dtype, device='npu'):
    # create data
    tile_size = 16
    block_q = 1  # decoding mode
    head_size_padded = triton.next_power_of_2(head_size)
    num_tokens = num_seqs  # decoding mode: 1 query token per sequence

    seq_lens = torch.tensor([32, 64, 128, 256], dtype=torch.int32, device=device)
    query_start_len = torch.zeros(num_seqs + 1, dtype=torch.int32, device=device)
    for i in range(num_seqs):
        query_start_len[i + 1] = query_start_len[i] + 1

    segm_max = torch.randn(num_tokens, num_query_heads, num_segments_per_seq, dtype=torch.float32, device=device)
    segm_expsum = torch.abs(torch.randn(num_tokens, num_query_heads, num_segments_per_seq, dtype=torch.float32, device=device)) + 0.1
    segm_output = torch.randn(num_tokens, num_query_heads, num_segments_per_seq, head_size_padded, dtype=dtype, device=device)
    output = torch.zeros(num_tokens, num_query_heads, head_size, dtype=dtype, device=device)

    # forward pass
    reduce_segments_fwd(output, segm_output, segm_max, segm_expsum, seq_lens, query_start_len,
                       num_seqs, num_query_heads, head_size, tile_size, block_q, num_segments_per_seq)

    # check result
    assert output.shape == (num_tokens, num_query_heads, head_size)
    print(f"reduce_segments {num_seqs},{num_query_heads},{head_size},{num_segments_per_seq} {dtype} PASSED!")
```
