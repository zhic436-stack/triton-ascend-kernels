# dequant_swiglu_quant

基于 Triton-Ascend 实现的反量化 + SwiGLU + 量化融合算子，对标 `torch_npu.npu_dequant_swiglu_quant`。

## 算子原型

```python
dequant_swiglu_quant(
    x,
    *,
    weight_scale=None,
    activation_scale=None,
    bias=None,
    quant_scale=None,
    quant_offset=None,
    group_index=None,
    activate_left=False,
    quant_mode=0,
    swiglu_mode=0,
    clamp_limit=7.0,
    glu_alpha=1.702,
    glu_bias=1.0,
    dst_type=torch.int8,
    round_mode="rint",
) -> (Tensor, Tensor)
```

## 输入参数

| 参数 | 类型 | 形状 | 必选 | 说明 |
|------|------|------|------|------|
| x | Tensor | [TokensNum, 2H] | 是 | 输入张量，支持 int32 / bfloat16 |
| weight_scale | Tensor | [groupNum, 2H] | 否 | 权重反量化系数，float32。int32 输入时必选 |
| activation_scale | Tensor | [TokensNum, 1] | 否 | 激活反量化系数，float32。int32 输入时必选 |
| bias | Tensor | - | 否 | 偏置，int32。group_index 非 None 时必须为 None |
| quant_scale | Tensor | [groupNum, H] | 否 | 平滑量化系数，float32 |
| quant_offset | Tensor | - | 否 | 量化偏移，float32。group_index 非 None 时必须为 None |
| group_index | Tensor | [groupNum] | 否 | 分组索引（count 模式），int64 |
| activate_left | bool | - | 否 | SwiGLU 激活方向，默认 False |
| quant_mode | int | - | 否 | 0=静态量化，1=动态量化，默认 0 |
| swiglu_mode | int | - | 否 | 0=标准 SwiGLU，1=变种 SwiGLU，默认 0 |
| clamp_limit | float | - | 否 | 变种 SwiGLU 的 clamp 限制，默认 7.0 |
| glu_alpha | float | - | 否 | 变种 SwiGLU 的 alpha，默认 1.702 |
| glu_bias | float | - | 否 | 变种 SwiGLU 的 bias，默认 1.0 |
| dst_type | torch.dtype | - | 否 | 输出类型：int8 / float8_e4m3fn / float8_e5m2，默认 int8 |
| round_mode | str | - | 否 | 舍入模式：rint / floor，默认 rint |

## 输出

| 输出 | 类型 | 形状 | 说明 |
|------|------|------|------|
| output | Tensor | [TokensNum, H] | 量化输出，dtype 由 dst_type 决定 |
| scale | Tensor | [TokensNum] | 量化 scale，float32 |

## 约束

- x 的最后一维必须是偶数（2H）
- int32 输入时，weight_scale 和 activation_scale 必选
- bfloat16 输入时，weight_scale、activation_scale、bias 必须为 None
- group_index 仅支持动态量化（quant_mode=1）
- group_index 非 None 时，bias 和 quant_offset 必须为 None
- group_index 求和不超过 TokensNum
- clamp_limit、glu_alpha、glu_bias 仅在 swiglu_mode=1 时生效

## 快速开始

```python
import torch
from src.dequant_swiglu_quant import dequant_swiglu_quant

# INT32 动态量化
x = torch.randint(-100, 100, (1024, 4096), dtype=torch.int32, device="npu")
weight_scale = torch.randn((1, 4096), dtype=torch.float32, device="npu")
activation_scale = torch.randn((1024, 1), dtype=torch.float32, device="npu")
quant_scale = torch.randn((1, 2048), dtype=torch.float32, device="npu")

output, scale = dequant_swiglu_quant(
    x, weight_scale=weight_scale, activation_scale=activation_scale,
    quant_scale=quant_scale, quant_mode=1,
)

# BF16 动态量化
x_bf16 = torch.randn((1024, 4096), dtype=torch.bfloat16, device="npu")
output, scale = dequant_swiglu_quant(x_bf16, quant_mode=1)
```
