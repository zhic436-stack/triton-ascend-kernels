# _correct_attn_cp_out_kernel 算子

## 算子介绍

`_correct_attn_cp_out_kernel` 是一个用于校正注意力输出的 Triton 算子。该算子应用 all-gathered lses（log-sum-exp values）来校正每个本地 rank 的注意力输出，并执行跨 rank 归约以获得最终的注意力输出。

## 功能说明

该算子主要用于分布式注意力计算场景，特别是在使用序列并行或张量并行时，需要对各 rank 的局部注意力输出进行校正和合并。

### 输入参数

- `outputs_ptr`: 输入张量指针，形状为 [B, H, D]
- `new_output_ptr`: 输出张量指针，形状为 [B, H, D]
- `lses_ptr`: log-sum-exp 值指针，形状为 [N, B, H]
- `vlse_ptr`: 输出 log-sum-exp 值指针，形状为 [B, H]
- `outputs_stride_B`: outputs 张量在 B 维度的步长
- `outputs_stride_H`: outputs 张量在 H 维度的步长
- `outputs_stride_D`: outputs 张量在 D 维度的步长
- `lses_stride_N`: lses 张量在 N 维度的步长
- `lses_stride_B`: lses 张量在 B 维度的步长
- `lses_stride_H`: lses 张量在 H 维度的步长
- `lse_idx`: log-sum-exp 索引
- `BLOCK_TASK`: 块大小（自动调优参数）
- `HEAD_DIM`: 头维度大小
- `N_ROUNDED`: N 的对齐值
- `IS_BASE_E`: 是否使用自然对数底 e

### 输出

- `new_output_ptr`: 校正后的注意力输出
- `vlse_ptr`: 合并后的 log-sum-exp 值

## 使用方法

### 运行测试

```bash
# 功能测试
pytest tests/test__correct_attn_cp_out_kernel.py::test_kernel -v

# 性能测试
pytest tests/test__correct_attn_cp_out_kernel.py::test_perf -v
```

### 调用示例

```python
import torch
import torch_npu
from kernel.correct_attn_cp_out_kernel import launch_correct_attn_cp_out_kernel

# 准备输入数据
input_data = {
    "outputs_ptr": outputs_tensor,
    "new_output_ptr": new_output_tensor,
    "lses_ptr": lses_tensor,
    "vlse_ptr": vlse_tensor,
    "outputs_stride_B": ...,
    "outputs_stride_H": ...,
    "outputs_stride_D": ...,
    "lses_stride_N": ...,
    "lses_stride_B": ...,
    "lses_stride_H": ...,
    "lse_idx": ...,
    "HEAD_DIM": 128,
    "N_ROUNDED": ...,
    "IS_BASE_E": True,
}

# 调用算子
launch_correct_attn_cp_out_kernel(input_data)
```

## 性能数据

当前 pt 文件 shape (batch=2, head=8, seq=128): 片上时间约 2.2-2.4 us
