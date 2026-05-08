# RMSNorm 算子详细设计文档

------

## 1. 基本信息

|     项目     |                             内容                             |
| :----------: | :----------------------------------------------------------: |
|   算子名称   |                           RMSNorm                            |
|   算子功能   | 对输入张量进行均方根归一化（Root Mean Square Layer Normalization） |
|   实现语言   |                   Triton DSL + Python 封装                   |
|   运行环境   |                Ascend PyTorch + Triton-Ascend                |
| 支持数据类型 |                   float32, float16                           |
|   精度要求   |           max_abs_err < 1e-5 (float32) / < 1e-3 (float16)   |
|   性能要求   |             不低于 PyTorch 原生 RMSNorm 性能                  |

------

## 2. 功能详细描述

### 2.1 核心功能

RMSNorm 是大模型常用的归一化操作，相比 LayerNorm 去掉了减去均值的部分，仅对输入的均方根进行归一化。计算公式如下：

$$
\operatorname{RmsNorm}(x_i)=\frac{x_i}{\operatorname{Rms}(\mathbf{x})} g_i, \quad \text { where } \operatorname{Rms}(\mathbf{x})=\sqrt{\frac{1}{n} \sum_{i=1}^n x_i^2+eps}
$$

其中 $x$ 为输入向量，$g$ 为可学习缩放权重，$eps$ 为数值稳定项。

### 2.2 维度语义

- 输入支持任意维度（1D ~ ND），归一化操作在**最后一维（特征维度）**上进行
- 内部将输入展平为 2D 处理：`[*dims, N] → [M, N]`，其中 M 为所有外轴乘积，N 为最后一维大小
- 输出保持与输入相同的 shape

### 2.3 算子计算流程

1. 沿最后一维计算输入各元素的平方和：$\sum x_i^2$
2. 除以 N 得到均方值：$\frac{1}{N}\sum x_i^2$
3. 加上 eps 后取 rsqrt（平方根倒数）：$1/\sqrt{mean\_square + eps}$
4. 将输入与 rstd 相乘得到归一化结果：$x * rstd$
5. 逐元素乘以缩放权重 $g$ 得到最终输出

### 2.4 典型场景示例

- 输入 x 为 `[B, T, N]` 维度（batch、seq_len、hidden_size）
- 对最后一维 N 进行 RMSNorm 归一化
- 输出保持 `[B, T, N]` 维度

------

## 3. 算子接口定义

### 3.1 Python 对外接口

```
def rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    RMSNorm 归一化

    参数：
        x:      输入 ND 张量，最后一维为特征维度
        weight: 缩放权重 1D 张量，长度等于 x.shape[-1]
        eps:    数值稳定项，默认 1e-5

    返回：
        y:    归一化后的 ND 张量，shape 与 x 相同
        rstd: 均方根倒数 1D 张量，长度等于 M（外轴乘积）
    """
```

### 3.2 参数约束

1. `x` 与 `weight` 必须在同一 Ascend NPU 设备
2. `weight.shape[0] == x.shape[-1]`
3. 特征维度 N 不能超过 64KB / element_size（当前上限为 16384 个 float32 / 32768 个 float16）
4. `weight` 必须为 1D 张量

------

## 4. 实现原理

### 4.1 维度变换与切分

1. 将输入 x 展平为 2D：`x.view(-1, x.shape[-1])` → `[M, N]`
2. M = 外轴乘积（并行调度粒度）
3. N = 特征维度（循环归约粒度）

### 4.2 并行策略

- **Grid 并行维度**：使用 M 维度启动 grid，每行独立计算
- **Block 切分**：将 N 按 BLOCK_SIZE 分块，两遍循环：
  - 第一遍：累加 $\sum x_i^2$，归约计算 rstd
  - 第二遍：加载 x 与 weight，计算归一化结果并写回
- **BLOCK_SIZE 确定**：`min(65536 // element_size, next_power_of_2(N))`
- **num_warps**：`min(max(BLOCK_SIZE // 256, 1), 8)`，根据 BLOCK_SIZE 自动选取

### 4.3 内存布局

- 输入 / 输出按行连续存储
- 每行内按 BLOCK_SIZE 分块循环读取，最大化 Ascend 芯片访存效率
- weight 在第二遍循环中按需加载
- rstd 写回大小为 M 的 1D 张量

### 4.4 融合计算

- 采用 fused kernel 实现：单次 grid 启动完成 rstd 计算和归一化缩放
- 避免 kernel launch 开销，提升整体计算效率

------

## 5. 输出 Shape 推导规则

设 x 原始 shape 为 `[d0, d1, ..., d_{k-1}, N]`，则：

- y 的 shape 与 x 完全相同：`[d0, d1, ..., d_{k-1}, N]`
- rstd 的 shape 为 `[M]`，其中 $M = \prod_{i=0}^{k-1} d_i$

------

## 6. 支持规格与约束

### 6.1 支持数据类型

| 数据对象 |        支持数据类型        |
| :------: | :------------------------: |
|  x / y   |    float32, float16    |
|  weight  |    float32, float16    |
|   rstd   |          float32          |
|   eps    |          float32          |

### 6.2 维度约束

- 输入支持任意维度（1D ~ ND）
- N （特征维度）上限受 64KB 限制：
  - float32：N ≤ 16384
  - float16：N ≤ 32768
- weight 必须为 1D，长度等于 N

### 6.3 精度与性能

- 精度标准（与 `torch.nn.functional.rms_norm` 或手动实现对比）：
  - float32：`max_abs_err < 1e-5`
  - float16：`max_abs_err < 1e-3`
- 性能标准：不低于 PyTorch 原生 RMSNorm 实现

------

## 7. 异常处理

|           异常场景           |           抛出异常           |
| :-------------------------: | :--------------------------: |
| x 与 weight 设备不匹配      |         RuntimeError         |
| weight 长度与 N 不匹配      |         RuntimeError         |
| 特征维度 N 超过 64KB 限制   |         RuntimeError         |
| x / weight 数据类型不匹配   |         TypeError            |

------

## 8. 测试用例设计

### 8.1 参数范围

```
Ms = [1, 16, 128, 1024]              # 外轴并行维度
Ns = [128, 256, 512, 1024, 2048, 4096, 8192]  # 特征维度
DTYPES = [torch.float32, torch.float16]
WEIGHT_MODES = ["ones", "random"]      # 权重模式
X_MODES = ["random", "zeros", "ones", "large"]  # 输入模式
```

### 8.2 用例生成方式

使用 `itertools.product` 对 M、N、dtype、weight_mode、x_mode 全组合生成 2D 精度测试用例。

### 8.3 总用例数

**2D 精度测试用例数 = 4 × 7 × 2 × 2 × 4 = 448**（部分超大 N 配置会被跳过）

### 8.4 多维输入测试

- 1D 输入：shape `[128]`
- 3D 输入：shape `[B=4, T=16, N=64]`
- 验证输出 shape 保持与输入一致

### 8.5 测试比对方式

- 精度比对基准：`torch.nn.functional.rms_norm`（可用时）或手动实现的 rms_norm
- 精度指标：`max_abs_err` / `mean_abs_err` / `max_rel_err`
- 性能比对：Triton 实现 vs PyTorch 原生，对比平均延迟（ms）与带宽（GB/s）

### 8.6 性能测试配置

```
configs = [
    (128, 768, float32),    (128, 768, float16),
    (1024, 768, float32),   (1024, 768, float16),
    (4096, 1024, float32),  (4096, 1024, float16),
    (1024, 4096, float32),  (1024, 4096, float16),
    (1024, 8192, float16),
]
```

------

## 9. 交付物清单

1. `kernel/rms_norm.py`：Triton 内核实现
2. `tests/test_rms_norm.py`：pytest 自动化测试（含精度 + 性能 + 多维输入）
3. 本设计文档 `README.md`
4. 测试报告、精度 / 性能对比表
