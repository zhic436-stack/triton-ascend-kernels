# _linear_attn_decode_kernel
## 产品支持情况
| 产品              | 是否支持 |
|:----------------|:----:|
| Atlas A2 训练系列产品 |  √   |
| Atlas A3 训练系列产品 |  √   |

## 功能说明
- 算子功能：线性注意力解码（Linear Attention Decoding）的前向计算，对每个batch和head，利用当前token的Query（q）、Key（k）、Value（v）以及KV缓存（key‑value外积状态）计算注意力输出，并原地更新KV缓存。
- 计算公式：
  对于给定head $h$，衰减率 $s_h = \text{slope\_rate}[h]$，当前token输入 $q, k, v \in \mathbb{R}^{D}$，历史KV外积状态 $M_{\text{old}} \in \mathbb{R}^{D \times D}$，
  $$M_{\text{new}} = k \otimes v + \exp(-s_h) \cdot M_{\text{old}}$$
  $$\text{output} = \sum_{i=1}^{D} q_i \cdot M_{\text{new}}[i, :] \quad \text{（即 } o_j = \sum_i q_i \cdot (M_{\text{new}})_{i,j} \text{）}$$

## 参数说明
| 参数名              | 输入/输出/属性 | 描述                                           | 数据类型                     | 数据形状                     |
|------------------|----------|----------------------------------------------|--------------------------|--------------------------|
| q_ptr            | 输入       | 当前token的Query张量，最内维连续                         | float32,float16,bfloat16 | [B, H, D]                |
| k_ptr            | 输入       | 当前token的Key张量                                | float32,float16,bfloat16 | [B, H, D]                |
| v_ptr            | 输入       | 当前token的Value张量                              | float32,float16,bfloat16 | [B, H, D]                |
| kv_cache_ptr     | 输入/输出    | KV缓存池，存储历史key‑value外积（建议float32）              | float32                  | [slots, H, D, D]         |
| slope_rate       | 输入       | 每头的衰减率（正数，核内计算exp(-slope)）                     | float32,float16,bfloat16 | [H]                      |
| slot_idx         | 输入       | 每个batch对应的cache槽位索引，-1表示跳过                    | int32,int64              | [B]                      |
| output_ptr       | 输出       | 注意力输出张量                                     | float32,float16,bfloat16 | [B, H, D]                |
| D                | 属性       | Query/Key/Value的特征维度                         | int32                    | 标量                       |
| qkv_b_stride     | 属性       | Q/K/V张量在batch维度的步幅                            | int32                    | 标量                       |
| qkv_h_stride     | 属性       | Q/K/V张量在head维度的步幅                             | int32                    | 标量                       |
| cache_b_stride   | 属性       | KV cache在slot维度的步幅                            | int32                    | 标量                       |
| cache_h_stride   | 属性       | KV cache在head维度的步幅                             | int32                    | 标量                       |
| cache_d0_stride  | 属性       | KV cache在外积行（Key维度）的步幅                        | int32                    | 标量                       |
| cache_d1_stride  | 属性       | KV cache在外积列（Value维度）的步幅                      | int32                    | 标量                       |
| BLOCK_SIZE       | 属性       | 原GPU版本D维度分块大小（当前版本未使用）                         | int32                    | 标量                       |

## 约束说明
- D维度限制：每个program内部需分配 $[D, D]$ 的寄存器空间，过大的D（>256）可能导致编译失败或性能下降，建议 $D \le 128$。
- 内存连续性：`q_ptr`、`k_ptr`、`v_ptr`、`output_ptr` 的最内维步长必须为1；KV cache的`cache_d1_stride`必须为1（列连续）。
- 精度建议：KV cache推荐保持float32以保障长序列数值稳定性。
- 输入合法性：`slot_idx` 中值为-1的条目对应的batch将被跳过；`slope_rate` 应为正值。

## 调用说明
| 调用方式     | 说明                                                                                     |
|----------|----------------------------------------------------------------------------------------|
| python调用 | 通过 `launch_linear_attn_decode_kernel` 接口间接调用 `_linear_attn_decode_kernel` 算子。 |

## 贡献说明
| 贡献者   | 贡献方   | 贡献算子                     | 贡献时间     | 贡献内容                                  |
|-------|-------|--------------------------|----------|---------------------------------------|
| yangbo | 个人开发者 | _linear_attn_decode_kernel | 2026/5   | _linear_attn_decode_kernel 算子适配华为昇腾硬件 |
