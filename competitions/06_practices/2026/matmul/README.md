

# Triton Matmul 算子设计文档

## 1. 项目内容

**算子名**：triton_matmul

**功能**：实现矩阵乘法计算 y = x1 @ x2

**平台**：Ascend NPU

**开发语言**：OpenAI Triton + Python

**支持数据类型**：float16（输入）+ float32（累加）→ float16（输出）

**精度标准**：max_diff < 1.0（相对 PyTorch 参考结果）


---

## 2. 算子接口定义

### Python 接口

```
def matmul(a, b) -> torch.Tensor
```

### 入参说明

- a：[M, K] 2 维张量，输入矩阵 A
- b：[K, N] 2 维张量，输入矩阵 B

### 返回值

- c：[M, N] 输出矩阵

### 格式约束

- 所有输入必须是 npu 张量
- 必须为 2 维张量
- 数据类型支持 float16 / bfloat16 / float32

---

## 3. 实现原理

### 计算公式

```
c = a @ b
c_ij = Σ_k a_ik * b_kj    for i in [0,M), j in [0,N)
```

### Grid 划分

- 对输出矩阵的 M、N 维度进行 2D 切块
- grid = (ceil(M/BLOCK_M) * ceil(N/BLOCK_N),)
- 每个程序负责一个 [BLOCK_M, BLOCK_N] 分块
- 使用 Grouped Ordering 提升 L2 缓存命中率

### 数据切分

- A 切分：[BLOCK_M, BLOCK_K]
- B 切分：[BLOCK_K, BLOCK_N]
- C 切分：[BLOCK_M, BLOCK_N]

### 数据搬运

- K 轴按 BLOCK_K 滑动循环，从全局内存加载
- 使用掩码防止 K 维度越界访问（other=0.0 填充）
- 使用边界掩码防止 M/N 维度越界写入
- 支持非连续张量步长

### 循环设计

```
accumulator = zeros([BLOCK_M, BLOCK_N], float32)
for k in range(0, ceil(K / BLOCK_K)):
    a_tile = load(A[k_block], mask=k_mask, other=0.0)
    b_tile = load(B[k_block], mask=k_mask, other=0.0)
    accumulator += dot(a_tile, b_tile)
c = accumulator.to(float16)
store(C, c, mask=mask_mn)
```

### Autotune 配置

7 组配置覆盖不同矩阵尺寸，key 为 [M, N, K]：

| 配置 | BLOCK_M | BLOCK_N | BLOCK_K | GROUP_M | stages | warps | 适用场景 |
|------|---------|---------|---------|---------|--------|-------|---------|
| 1 | 128 | 256 | 64 | 8 | 3 | 8 | 大矩阵高性能 |
| 2 | 128 | 128 | 32 | 8 | 4 | 4 | 平衡通用 |
| 3 | 64 | 32 | 32 | 8 | 5 | 2 | 小矩阵优化 |
| 4 | 64 | 256 | 32 | 8 | 4 | 4 | 中等矩阵 |
| 5 | 128 | 64 | 32 | 8 | 4 | 4 | 方形矩阵 |
| 6 | 64 | 128 | 32 | 8 | 4 | 4 | 窄矩阵 |
| 7 | 64 | 64 | 32 | 8 | 5 | 2 | 小矩阵通用 |

---

## 4. 规格约束

- 输入必须是 2D 张量
- A 的 K 维度必须等于 B 的 K 维度
- 支持任意对齐或非对齐尺寸（通过边界掩码保护）
- 设备仅限 Ascend NPU
- 输入 dtype 支持 float16 / bfloat16 / float32
- 输出 dtype 固定为 float16

---

## 5. 精度标准

### 精度标准

- 最大绝对误差 max_diff < 1.0（float16 精度下）
- 与 PyTorch `torch.matmul` 结果对齐
- 随机种子 42 用于可复现测试

---

## 6. 测试用例设计

### 测试参数范围

- M：[32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
- N：[32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
- K：[32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
- 非对齐尺寸：[33×31×33, 60×70×80, 120×130×120, 300×257×250, 513×513×513, 1000×1030×1020, 2050×2040×2050, 4000×4100×4100]
- 数据类型：float16
- 随机种子：42

### 用例数量

- 对齐尺寸：9 组
- 非对齐尺寸：8 组
- 每次运行包含精度验证 + 性能 Benchmark

### 测试内容

- 精度测试：逐元素对比 Triton 与 PyTorch 结果，输出 max_diff / mean_diff
- 性能测试：使用 `triton.testing.do_bench` 测量耗时，计算 TFLOPS

---

## 7. 算子使用样例

```python
import torch
import torch_npu
from kernel.matmul import matmul

M, N, K = 4096, 4096, 4096
a = torch.randn(M, K, device='npu', dtype=torch.float16)
b = torch.randn(K, N, device='npu', dtype=torch.float16)

c = matmul(a, b)
print(c.shape)  # torch.Size([4096, 4096])
```

