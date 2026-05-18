

# Triton Addmm 算子设计文档

## 1. 项目内容

**算子名**：triton_addmm

**功能**：实现矩阵乘加缩放偏置计算 y = alpha  \*x1 @ x2 + beta\*  bias

**平台**：NVIDIA GPU / Ascend GPU

**开发语言**：OpenAI Triton + Python

**支持数据类型**：float32, float16

**精度标准**：rtol=1e-3, atol=1e-4

**性能标准**：达到 0.9×AscendC 性能

## 2. 算子接口定义

### Python 接口

```
def triton_addmm(x1, x2, bias, alpha=1.0, beta=1.0) -> torch.Tensor
```



### 入参说明

- x1：[M, K] 2 维张量，输入矩阵
- x2：[K, N] 2 维张量，输入矩阵
- bias：[M, N] 2 维张量，偏置矩阵
- alpha：矩阵乘结果的缩放因子
- beta：偏置的缩放因子

### 返回值

- y：[M, N] 输出矩阵

### 格式约束

- 所有输入必须是 cuda 张量
- 必须为 2 维张量
- 数据类型仅限 float32 /float16

------

## 3. 实现原理

### 计算公式

```
y = alpha * (x1 @ x2) + beta * bias
```

### Grid 划分

- 对输出矩阵的 M、N 维度进行 2D 切块
- grid = (ceil(M/BLOCK_M), ceil(N/BLOCK_N))
- 每个线程块负责一个 [BLOCK_M, BLOCK_N] 分块

### 数据切分

- x1 切分：[BLOCK_M, BLOCK_K]
- x2 切分：[BLOCK_K, BLOCK_N]
- bias 切分：[BLOCK_M, BLOCK_N]

### 数据搬运

- 从全局内存循环加载 K 轴分块
- 使用掩码防止越界访问
- 支持非连续张量

### 循环设计

- K 轴按 BLOCK_K 滑动循环
- 循环内执行矩阵乘并累加（reduce）
- 循环结束后统一执行缩放与偏置计算

------

## 4. 规格约束

- 输入必须是 2D 张量
- x1 的 K 维度必须等于 x2 的 K 维度
- bias 形状必须等于 [M, N]
- 设备仅限 CUDA
- 支持 dtype：float32、float16

------

## 5. 性能与精度标准

### 精度标准

- 相对误差 rtol = 1e-3
- 绝对误差 atol = 1e-4
- 与 PyTorch 计算结果对齐

### 性能标准

- 算子性能 ≥ 0.9 × AscendC 性能
- 大矩阵场景下达到高性能分块矩阵乘效率

------

## 6. 测试用例设计

### 测试参数范围

- M：[1, 15, 495]
- N：[1, 160, 5333]
- K：[63, 96, 196, 1024, 1536]
- 缩放因子：torch.float32: [[0.001, -0.999], [-0.999,1.001], [100.001,-1.001], [-100.999,1.001]],
           torch.float16: [[0.001, -0.999], [-0.999,1.001]][0.001, -0.999, 100.001, -100.999]
- 数据类型：float32, float16
- 随机种子：123

### 用例数量

- 总用例数：3 × 3 × 5 × (4 + 2) = 270 条

### 测试内容

- 精度测试：对比 PyTorch 结果
- 性能测试：大矩阵耗时 benchmark

------

## 7. 算子使用样例

```
import torch
from addmm import triton_addmm

M, N, K = 256, 256, 128
x1 = torch.randn(M, K, dtype=torch.float16)
x2 = torch.randn(K, N, dtype=torch.float16)
bias = torch.randn(M, N, dtype=torch.float16)

y = triton_addmm(x1, x2, bias, alpha=0.5, beta=2.0)
```

------

## 8. 错误处理

- 输入不是 2D 张量 → 抛出 ValueError
- x1 与 x2 的 K 维度不匹配 → 抛出异常
- bias 形状与 [M, N] 不一致 → 抛出异常
- 非 cuda 设备 → 触发 Triton 内部异常
- 越界内存访问 → 使用掩码安全保护
