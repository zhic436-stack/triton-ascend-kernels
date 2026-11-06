# 算子列表

本文档列出仓库当前提供的算子接口，并给出实现代码和功能测试用例的位置。除特别说明外，算子面向昇腾 NPU；测试用例通常需要在配置好 Triton-Ascend 和昇腾运行环境后执行。

## 注意力与线性注意力

| 算子 | 说明 | 接口/实现 | 测试 |
| --- | --- | --- | --- |
| Top-K 稀疏注意力 | 基于 Top-K 索引的稀疏注意力，支持前向和反向 | [`topk_sparse_attention`](../src/triton_ascend_kernels/attention/nsa_topk_sparse_attention.py) | [`test_nsa_topk_sparse_attention.py`](../tests/attention/test_nsa_topk_sparse_attention.py) |
| Paged Attention | 基于分页 KV Cache 的注意力 | [`paged_attention_fwd`](../src/triton_ascend_kernels/attention/paged_attention.py) | [`test_paged_attention.py`](../tests/attention/test_paged_attention.py) |
| Decoder MHA Attention | Decoder 阶段多头注意力，支持普通和分块归约路径 | [`decode_attention_fwd`](../src/triton_ascend_kernels/attention/decoder_mha_attention.py) | [`test_decoder_mha_attention.py`](../tests/attention/test_decoder_mha_attention.py) |
| DSA Lightning Indexer | DeepSeek Sparse Attention 的 Lightning Indexer | [`dsa_lightning_indexer_forward`](../src/triton_ascend_kernels/attention/dsa_lightning_indexer.py) | [`test_dsa_lightning_indexer_forward.py`](../tests/attention/test_dsa_lightning_indexer_forward.py) |
| DSA Prefill | DSA Prefill 阶段稀疏 Flash Attention | [`dsa_prefill_forward`](../src/triton_ascend_kernels/attention/dsa_prefill.py) | [`test_dsa_prefill_forward.py`](../tests/attention/test_dsa_prefill_forward.py) |
| DSA Decode | DSA Decode 阶段稀疏 Flash Attention | [`dsa_decode_forward`](../src/triton_ascend_kernels/attention/dsa_decode.py) | [`test_dsa_decode_forward.py`](../tests/attention/test_dsa_decode_forward.py) |
| Compressor | Token 压缩算子（机制源自 DeepSeek-V3.2-Exp DSA 的压缩 KV 分支）：双投影 GEMM + softmax 门控池化 + RMSNorm + state cache 跨段累积，支持变长 packed/BSND、block_table 与 host list 直通 | [`compressor`](../src/triton_ascend_kernels/attention/compressor.py) | [`test_compressor.py`](../tests/attention/test_compressor.py) |
| Flash Attention JVP | Flash Attention v2 forward + JVP（Algorithm 2 闭式解，同时输出注意力 O 与其切线 tO）：exp2 域 online softmax、O/A/B/r 四累加器，exact-tile 快路径 + masked 回退双直线内核、910B3/950PR 芯片参数分派 | [`flash_attn_jvp_fwd`](../src/triton_ascend_kernels/attention/flash_attn_jvp.py) | [`test_flash_attn_jvp.py`](../tests/attention/test_flash_attn_jvp.py) |
| Chunk Local Cumsum | 分块线性注意力中的局部累积和 | [`chunk_local_cumsum`](../src/triton_ascend_kernels/attention/fla/cumsum.py)、[`chunk_local_cumsum_fla`](../src/triton_ascend_kernels/attention/fla/cumsum_fla.py) | [`test_chunk_local_cumsum_fla.py`](../tests/attention/test_chunk_local_cumsum_fla.py) |
| Chunk Scaled Dot KKT | 分块 Scaled Dot KKT 前向计算 | [`chunk_scaled_dot_kkt_fwd`](../src/triton_ascend_kernels/attention/fla/chunk_scaled_dot_kkt.py) | 暂无独立测试 |
| Chunk Scaled Dot KKT FLA | FLA 版本分块 Scaled Dot KKT 前向计算 | [`chunk_scaled_dot_kkt_fla_fwd`](../src/triton_ascend_kernels/attention/fla/chunk_scaled_dot_kkt_fla.py) | [`test_chunk_scaled_dot_kkt_fla.py`](../tests/attention/test_chunk_scaled_dot_kkt_fla.py) |
| Solve Tril | 分块下三角矩阵求逆/求解 | [`solve_tril`](../src/triton_ascend_kernels/attention/fla/solve_tril.py) | 暂无独立测试 |
| Solve Tril FLA | FLA 版本分块下三角矩阵求逆/求解 | [`solve_tril_fla`](../src/triton_ascend_kernels/attention/fla/solve_tril_fla.py) | [`test_solve_tril_fla.py`](../tests/attention/test_solve_tril_fla.py) |
| Chunk Gated Delta Rule | 分块 Gated Delta Rule 前向计算 | [`chunk_gated_delta_rule_fwd`](../src/triton_ascend_kernels/attention/fla/chunk.py) | [`test_chunk_gated_delta_rule_fwd.py`](../tests/attention/test_chunk_gated_delta_rule_fwd.py) |
| Chunk Gated Delta Rule H | Gated Delta Rule 的状态 `H` 分块计算 | [`chunk_gated_delta_rule_fwd_h`](../src/triton_ascend_kernels/attention/fla/chunk_delta_h.py) | 暂无独立测试 |
| Chunk Output | 分块线性注意力输出计算 | [`chunk_fwd_o`](../src/triton_ascend_kernels/attention/fla/chunk_o.py) | 暂无独立测试 |
| Recompute W/U | 分块线性注意力中的 `W/U` 重计算 | [`recompute_w_u_fwd`](../src/triton_ascend_kernels/attention/fla/wy_fast.py) | 暂无独立测试 |

## 损失函数

| 算子 | 说明 | 接口/实现 | 测试 |
| --- | --- | --- | --- |
| Cross Entropy | Triton 实现的交叉熵损失，支持反向传播 | [`CrossEntropyLoss`](../src/triton_ascend_kernels/loss/cross_entropy.py) | [`test_cross_entropy.py`](../tests/loss/test_cross_entropy.py) |
| Fused Linear Cross Entropy | 融合线性层与交叉熵，减少中间 logits 的显存占用 | [`fused_linear_cross_entropy`](../src/triton_ascend_kernels/loss/fused_linear_cross_enrtopy.py)、[`FusedLinearCrossEntropyLoss`](../src/triton_ascend_kernels/loss/fused_linear_cross_enrtopy.py) | [`test_fused_linear_cross_entropy.py`](../tests/loss/test_fused_linear_cross_entropy.py) |
| VeRL Linear Cross Entropy | VeRL 场景的融合线性层交叉熵 | [`LinearCrossEntropy`](../src/triton_ascend_kernels/loss/verl_linear_cross_entropy.py) | [`test_verl_linear_cross_entropy.py`](../tests/loss/test_verl_linear_cross_entropy.py) |
| GRPO Loss | GRPO 损失计算 | [`GRPOLoss`](../src/triton_ascend_kernels/loss/grpo_loss.py) | [`test_grpo_loss.py`](../tests/loss/test_grpo_loss.py) |
| GRPO Loss (Logits) | 基于 logits 的优化 GRPO 损失，支持反向传播 | [`GRPO_Loss_Optimized`、`grpo_compute_loss_torch`](../src/triton_ascend_kernels/loss/grpo_loss_logits.py) | [`test_grpo_loss_logits.py`](../tests/loss/test_grpo_loss_logits.py) |

## 归一化与激活

| 算子 | 说明 | 接口/实现 | 测试 |
| --- | --- | --- | --- |
| L2 Norm | L2 归一化前向计算 | [`l2norm_fwd`](../src/triton_ascend_kernels/norm/l2norm.py) | [`test_l2norm.py`](../tests/norm/test_l2norm.py) |
| L2 Norm FLA | FLA 使用的 L2 归一化前向/反向计算 | [`l2norm_fwd_fla`、`l2norm_bwd_fla`](../src/triton_ascend_kernels/norm/l2_norm_fla.py) | [`test_l2norm_fla.py`](../tests/norm/test_l2norm_fla.py) |
| Layer Norm Gated | 带门控的 LayerNorm 前向计算 | [`layer_norm_fwd`](../src/triton_ascend_kernels/norm/norm_gated.py) | [`test_norm_gated.py`](../tests/norm/test_norm_gated.py) |
| RMSNorm | RMSNorm 前向/反向及模块封装 | [`rms_norm`、`RMSNorm`](../src/triton_ascend_kernels/norm/rms_norm.py) | [`test_rms_norm.py`](../tests/norm/test_rms_norm.py) |
| Batch-Invariant RMSNorm | 批次无关的 RMSNorm | [`rms_norm_batch_invariant`](../src/triton_ascend_kernels/norm/rms_norm_batch_invariant.py) | [`test_rms_norm_batch_invariant.py`](../tests/norm/test_rms_norm_batch_invariant.py) |
| SwiGLU | SwiGLU MLP 及模型变体封装 | [`SwiGLUMLP`、`Phi3SwiGLUMLP`、`Qwen3MoeSwiGLUMLP`](../src/triton_ascend_kernels/activation/swiglu.py) | [`test_swiglu.py`](../tests/activation/test_swiglu.py) |

## 矩阵运算与量化

| 算子 | 说明 | 接口/实现 | 测试 |
| --- | --- | --- | --- |
| Matmul | Triton 矩阵乘法 | [`matmul`](../src/triton_ascend_kernels/gemm/matmul.py) | [`test_matmul.py`](../tests/gemm/test_matmul.py) |
| Scaled MM | 带缩放因子的矩阵乘法 | [`triton_scaled_mm`](../src/triton_ascend_kernels/gemm/triton_scaled_mm.py) | [`test_scaled_mm_kernel.py`](../tests/gemm/test_scaled_mm_kernel.py) |
| AWQ Dequantize | AWQ 权重反量化 | [`awq_dequantize_triton`](../src/triton_ascend_kernels/gemm/awq_triton.py) | [`test_awq_dequantize_triton.py`](../tests/gemm/test_awq_dequantize_triton.py) |
| AWQ GEMM | AWQ 量化权重矩阵乘法 | [`awq_gemm_triton`](../src/triton_ascend_kernels/gemm/awq_triton.py) | [`test_awq_gemm_kernel.py`](../tests/gemm/test_awq_gemm_kernel.py) |

## MoE、卷积与索引

| 算子 | 说明 | 接口/实现 | 测试 |
| --- | --- | --- | --- |
| Fused GDN Gating | 融合 Gated Delta Network 门控 | [`fused_gdn_gating`](../src/triton_ascend_kernels/moe/fused_gdn_gating.py) | [`test_fused_gdn_gating.py`](../tests/moe/test_fused_gdn_gating.py) |
| Fused Recurrent Gated Delta Rule | 融合循环 Gated Delta Rule | [`fused_recurrent_gated_delta_rule`](../src/triton_ascend_kernels/moe/fused_recurrent.py) | [`test_fused_recurrent.py`](../tests/moe/test_fused_recurrent.py) |
| Causal Conv1D Update | 自回归 Causal Conv1D 状态更新 | [`causal_conv1d_update`](../src/triton_ascend_kernels/conv/causal_conv1d_update.py) | [`test_causal_conv1d_update.py`](../tests/conv/test_causal_conv1d_update.py) |
| Convert Request Index | 将 request 内索引转换为全局索引 | [`triton_convert_req_index_to_global_index`](../src/triton_ascend_kernels/index/convert_index.py) | [`test_convert_index.py`](../tests/index/test_convert_index.py) |
| Rotary Embedding | 融合 Rotary Embedding 计算 | [`fused_rotary_emb`](../src/triton_ascend_kernels/index/fused_rotary_emb.py) | [`test_fused_rotary_emb.py`](../tests/index/test_fused_rotary_emb.py) |
| RoPE | RoPE 前向/反向及位置编码封装 | [`triton_rope`、`triton_rotary_pos_emb`](../src/triton_ascend_kernels/index/rope.py) | [`test_rope.py`](../tests/index/test_rope.py) |
| Pack/Unpack Sequence | 序列打包与解包 | [`pack_seq_triton`、`unpack_seq_triton`](../src/triton_ascend_kernels/index/pack_unpack.py) | [`test_pack_unpack.py`](../tests/index/test_pack_unpack.py) |

## 确定性与后处理

| 算子 | 说明 | 接口/实现 | 测试 |
| --- | --- | --- | --- |
| Batch-Invariant MM/BMM/Matmul | 批次无关的矩阵乘法及批量矩阵乘法 | [`mm_batch_invariant`、`bmm_batch_invariant`、`matmul_batch_invariant`](../src/triton_ascend_kernels/deterministic/mm_batch_invariant.py) | [`test_mm_batch_invariant.py`](../tests/deterministic/test_mm_batch_invariant.py) |
| Batch-Invariant Linear/AddMM | 批次无关的线性层和带 bias 矩阵乘法 | [`linear_batch_invariant`、`addmm_batch_invariant`](../src/triton_ascend_kernels/deterministic/mm_batch_invariant.py) | [`test_mm_batch_invariant.py`](../tests/deterministic/test_mm_batch_invariant.py) |
| Batch-Invariant Mean | 批次无关的 Mean reduction | [`mean_batch_invariant`](../src/triton_ascend_kernels/deterministic/mean_batch_invariant.py) | [`test_mean_batch_invariant.py`](../tests/deterministic/test_mean_batch_invariant.py) |
| Batch-Invariant LogSoftmax | 批次无关的 LogSoftmax | [`log_softmax_batch_invariant`](../src/triton_ascend_kernels/deterministic/log_softmax_batch_invariant.py) | [`test_log_softmax_batch_invariant.py`](../tests/deterministic/test_log_softmax_batch_invariant.py) |
| Sample Recovered Tokens | 采样恢复 token 的后处理 | [`sample_recovered_tokens_triton`](../src/triton_ascend_kernels/postprocess/reject_sample_recovered_tokens.py) | [`test_reject_sample_recovered_tokens.py`](../tests/postprocess/test_reject_sample_recovered_tokens.py) |
| Expand Batch to Tokens | 将 batch 级数据扩展到 token 级 | [`expand_batch_to_tokens`](../src/triton_ascend_kernels/postprocess/expand_batch_to_tokens.py) | [`test_expand_batch_to_tokens.py`](../tests/postprocess/test_expand_batch_to_tokens.py) |

## 说明

- 表中“接口/实现”链接指向算子公开 Python 接口所在的源码文件；文件中的 `*_kernel` 等名称是实现细节，通常不作为独立用户接口。
- 标注“暂无独立测试”的算子已经在源码中提供并由 `attention.fla` 导出，但当前 `tests/` 中没有与其一一对应的功能测试文件。
- 基准测试位于 [`benchmark/`](../benchmark)，按 `attention`、`loss`、`gemm`、`moe` 等目录组织；其覆盖范围不等同于功能测试覆盖范围。
