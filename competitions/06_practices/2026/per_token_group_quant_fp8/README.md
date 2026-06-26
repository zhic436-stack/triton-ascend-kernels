# Per\-Token Group Quant FP8 for Ascend NPU Design Document

# per\_token\_group\_quant\_fp8 算子设计文档

## 1\. 算子基本信息

|项目|内容|
|---|---|
|算子名称|per\_token\_group\_quant\_fp8|
|功能描述|实现**per token**维度下，基于分组（group）的 float8 类型量化计算，支持 ue4m3、ue5m2 两种浮点 8 量化格式，输出量化后张量与对应缩放因子|
|适配平台|Ascend NPU|
|依赖环境|PyTorch、AscendC、CANN 工具链|
|精度标准|相对误差 atol=1e\-3|，绝对误差 atol=1e\-3|
|性能标准|性能 ≥ 0\.9×AscendC 基线性能|

## 2\. 算子接口定义

### 2\.1 Python 接口（PyTorch 绑定）

```python
def per_token_group_quant_fp8(
    x: torch.Tensor,
    group_size: int,
    eps: float,
    dtype: torch.dtype,
    out_q: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    实现per token分组的float8量化计算

    参数:
        x: 输入张量，维度=2
        group_size: 量化分组大小
        eps: 防止除零的最小值
        dtype: 输出量化张量的数据类型
        out_q: 可选输出量化张量，未提供则自动创建

    返回:
        tuple[torch.Tensor, torch.Tensor]: (量化后的张量, 缩放因子张量)
    """
```

### 2\.2 入参说明

|参数名|类型|约束|描述|
|---|---|---|---|
|x|torch\.Tensor|ndim = 2，支持 float32/float16/bfloat16|量化输入特征张量，通常 shape 为`\[num\_tokens, hidden\_dim\]`|
|group\_size|int|正整数，需整除 hidden 维度|量化分组大小，沿 hidden 维度切分分组|
|eps|float|≥ 1e\-10|数值稳定性参数，避免分母为 0|
|dtype|torch\.dtype|仅支持 float8 相关类型|输出量化张量的数据类型|
|out\_q|torch\.Tensor|可选，shape 与输入 x 一致|预分配的输出量化张量|

### 2\.3 返回值说明

|返回值|类型|描述|
|---|---|---|
|量化张量|torch\.Tensor|float8 类型量化结果，shape 与输入 x 完全一致|
|缩放因子|torch\.Tensor|每组对应的缩放因子，shape 为`\[num\_tokens, num\_groups\]`|

## 3\. 支持功能与数据类型

### 3\.1 量化格式

- 支持**ue4m3**（无符号 float8，4 位指数、3 位尾数）

- 支持**ue5m2**（无符号 float8，5 位指数、2 位尾数）

### 3\.2 输入数据类型

- 输入`x`支持：`float32`、`float16`、`bfloat16`

- 输出：固定为 float8 类型

### 3\.3 格式约束

- 输入张量维度≥2，默认适配`\[num\_tokens, hidden\_dim\]`格式

- 分组大小`group\_size`必须**整除 hidden 维度**

- 缩放因子存储格式支持行主序 / 列主序切换

## 4\. 实现原理

### 4\.1 核心量化计算公式

算子基于**per token 分组绝对值最大值量化**，核心公式如下：

1. 分组绝对值最大值计算
$max_{abs}^g = \max(|x_{token, group}|)$

2. 缩放因子计算
$scale^g = \frac{max_{abs}^g}{fp8_{max} + eps}$
其中：

- $fp8_{max}$：对应 float8 格式的最大值（ue4m3/ue5m2 各自的极值）

- $eps$：入参防除零参数

3. 量化计算
$x_{quant} = \text{clamp}(\frac{x}{scale^g}, -fp8_{max}, fp8_{max})$

### 4\.2 数据切分与 Group 划分规则

1. **基础维度定义**

    - 输入张量 shape：`\[N, D\]`（N=num\_tokens，token 数量；D=hidden\_dim，特征维度）

    - 分组大小：`G`（group\_size）

    - 分组数量：$M = D // G$

2. **Group 切分逻辑**

    - 沿**特征维度 D**进行均匀切分，每个 group 包含 G 个连续特征值

    - 每个 token 独立计算所有分组的缩放因子，即**per token \+ per group**双维度量化

    - 切分后数据格式：`\[N, M, G\]`（N 个 token，每个 token 包含 M 个 group，每个 group 包含 G 个特征）

3. **计算粒度**

    - 逐 token：每个 token 的量化计算相互独立

    - 逐 group：每个 group 单独计算缩放因子，实现细粒度量化

### 4\.3 并行计算 Grid 划分（AscendC 核函数）

基于 Ascend NPU 的多核并行特性，做如下网格划分：

1. **Block 划分**：Block 维度对应`num\_tokens`，每个 Block 处理一个 token 的所有分组量化

2. **Thread 划分**：Thread 维度对应`num\_groups`，每个线程处理一个分组的最大值计算、scale 计算、量化计算

3. **数据搬运**：采用连续内存读取，按 group 为单位加载数据，提升内存访问效率

## 5\. 规格约束

1. **输入维度**：张量维度，主流场景支持`\[N, D\]`二维输入

2. **数据类型**：输入仅支持 float32、float16、bfloat16；输出仅支持 float8

3. **分组约束**：group\_size 必须为正整数，且**严格整除输入特征维度 D**

4. **量化格式**：仅支持 ue4m3、ue5m2 两种无符号 float8 格式

5. **内存布局**：默认连续张量，支持缩放因子行主序 / 列主序配置

6. **设备约束**：仅支持 Ascend NPU 950

## 6\. 性能与精度标准

### 6\.1 精度标准

- 相对误差：$rtol = 1e-3$

- 绝对误差：$atol = 1e-3$

- 验证方式：量化反量化后与原始输入计算误差，满足上述阈值

### 6\.2 性能标准

- 算子执行性能 ≥ $0.9 \times AscendC$ 基线性能

- 测试基准：典型输入 shape`\[2048, 4096\]`、group\_size=128、bfloat16 输入

## 7\. 测试用例设计

### 7\.1 测试参数范围

|参数类别|参数名称|取值范围|
|---|---|---|
|Token 维度|NUM\_TOKENS|\[7, 2050\]|
|特征维度|DIM|\[512, 4096, 5120, 13824\]|
|分组大小|GROUP\_SIZE|\[512, 128, 64\]|
|输入类型|DTYPES|\[torch\.bfloat16, torch\.float16, torch\.float32\]|
|随机种子|SEEDS|\[123\]|

### 7\.2 用例生成方式

使用`itertools\.product`生成全量参数组合，覆盖所有边界与典型场景。

### 7\.3 用例数量计算

### 7\.4 核心测试场景

1. **边界场景**：token 数 = 7（最小 token）、dim=512（最小特征）

2. **典型场景**：token 数 = 2050、dim=4096、group\_size=128（大模型推理主流配置）

3. **格式覆盖**：全量 float8 格式、全量输入数据类型、全量缩放因子存储格式

4. **精度验证**：固定随机种子，校验量化反量化误差

5. **性能验证**：典型 shape 测试性能达标

## 8\. 算子使用示例

```python
import torch

# 构造输入张量
num_tokens = 2048
hidden_dim = 4096
x = torch.randn(num_tokens, hidden_dim, dtype=torch.bfloat16, device="npu")

# 算子参数
group_size = 128
eps = 1e-10
dtype = torch.float8_e4m3fn

# 执行量化
out_q, scales = torch.ops.my_ops.per_token_group_quant_fp8(
    x=x,
    group_size=group_size,
    eps=eps,
    dtype=dtype
)

# 输出结果shape
print("量化张量shape:", out_q.shape)  # [2048, 4096]
print("缩放因子shape:", scales.shape)  # [2048, 32]
```

## 9\. 异常处理

1. **输入维度异常**：输入张量维度 \&lt; 2，抛出`ValueError`

2. **分组不整除异常**：group\_size 无法整除 hidden\_dim，抛出`ValueError`

3. **数据类型异常**：输入非 float32/float16/bfloat16，抛出`TypeError`

4. **eps 异常**：eps\&lt;1e\-10，自动修正为 1e\-10 并打印警告

5. **设备异常**：输入非 NPU 张量，自动迁移至 NPU 并执行

## 10\. 总结

1. 本算子实现**per token \+ 分组**的 float8 量化，支持 ue4m3/ue5m2 两种格式，满足大模型推理量化需求

2. 核心基于绝对值最大值量化，计算效率高、精度损失可控，精度满足 rtol=1e\-3、atol=1e\-3

3. 测试用例全覆盖 288 种参数组合，保障算子功能、精度、性能达标

4. 适配 Ascend NPU 多核并行架构，性能满足 0\.9×AscendC 基线标准
