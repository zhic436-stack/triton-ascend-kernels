### Triton编程开发体验



#### 算子列表：

| 算子分类   | 算子                      | 硬件分类 | 模型               | 三方算子库                                 | AscendC对比 |
| ---------- | ------------------------- | -------- | ------------------ | ------------------------------------------ | ----------- |
| activation | SwiGlu                    | vector   | Qwen/DS/Kimi/GLM   | vLLM/Liger-kernel/mojo_opset               | √           |
| activation | SoftmaxV2                 | vector   | Qwen/DS/Kimi/GLM   | vLLM/sglang/FBGEMM/FlagGems/Liger-kernel   | √           |
| index      | GatherV2                  | vector   | Qwen/DS/Kimi/GLM   | vLLM/sglang/FBGEMM/FlagGems                | √           |
| loss       | L2Loss                    | vector   |                    | vLLM/sglang/FlagGems                       | √           |
| matmul     | MatmulV3                  | cube     | Qwen/DS/Kimi/GLM   | vLLM/sglang/FlagGems/mojo_opset            | √           |
| norm       | RMSNorm                   | vector   | Qwen/DS/Kimi/GLM   | vLLM/sglang/Liger-kernel/mojo_opset        | √           |
| optim      | AdamApplyOne              | vector   |                    |                                            | √           |
| quant      | AscendQuant               | vector   |                    |                                            | √           |
| vfusion    | ScaledMaskedSoftmaxV2     | vector   | Qwen/DS/Kimi/GLM   |                                            | √           |
| moe        | MoeGatingTopK             | vector   | Qwen/DS/Kimi/GLM   | vLLM                                       | √           |
| embedding  | RotaryPositionEmbedding   | vector   | Qwen/DS/Kimi/GLM   | vLLM/sglang/FBGEMM/Liger-kernel/mojo_opset | √           |
| image      | UpsampleBicubic2d         | vector   | hunyuan/wan/QwenVL | FlagGems                                   | √           |
| image      | AvgDown3D                 | vector   | hunyuan/wan/QwenVL |                                            |             |
| image      | DupUp3D                   | vector   | hunyuan/wan/QwenVL |                                            |             |
| quant      | awq_triton                | vector   |                    | sglang                                     |             |
| quant      | per_token_group_quant_fp8 | vector   |                    | vLLM/FlagGems                              |             |
| attention  | FlashAttentionScore       | CV融合   | Qwen/DS/Kimi/GLM   | vLLM/sglang/FBGEMM/FlagGems/mojo_opset     |             |
| attention  | DiffusionAttention        | CV融合   | Diffusion/DiT       | mojo_opset                                 |             |
| gmm        | fp8_GroupedMatmul         | CV融合   | Qwen/DS/Kimi/GLM   | sglang/FBGEMM/mojo_opset                   |             |
| matmul     | addmm                     | CV融合   | GR                 | FlagGems                                   |             |
| optim      | efficient_entropy_forward | CV融合   | OneRec             | verl                                       |             |
