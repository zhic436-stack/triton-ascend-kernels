# Gather 算子详细设计文档



------

## 1. 基本信息

表格

|     项目     |                             内容                             |
| :----------: | :----------------------------------------------------------: |
|   算子名称   |                            Gather                            |
|   算子功能   | 沿输入 Tensor 指定轴 axis，根据 indices 索引表提取对应切片数据 |
|   实现语言   |                   Triton DSL + Python 封装                   |
|   运行环境   |                Ascend PyTorch + Triton-Ascend                |
| 支持数据类型 | float32, float16, int8, uint8, int16, uint16, int32, uint32  |
|   精度要求   |           与 Ascend C 实现完全 bit 等价（误差 0）            |
|   性能要求   |              不低于 Ascend C 实现性能的 0.9 倍               |

------

## 2. 功能详细描述

### 2.1 核心功能

Gather 算子用于**在输入张量的指定轴上，根据索引张量选取子张量并拼接输出**。

输入为任意 ND 张量，在 axis 轴上根据 indices 逐索引读取切片，最终输出与输入同类型、维度结构由索引决定的新张量。

### 2.2 维度语义

设输入 `x` 为 N 维张量：

- 最外层维度为 0 轴，最内层维度为 N-1 轴

- 以 axis 为分界，将张量逻辑划分为三部分：

  - **外轴（outer）**：`0 ~ axis-1` 所有维度合并，用于并行调度
  - **索引轴（gather axis）**：`axis` 维度，按 indices 取值
  - **内轴（inner）**：`axis+1 ~ N-1` 所有维度合并，作为连续数据块读取



### 2.3 索引行为

- 每个索引对应 `axis` 维度上的一个完整切片
- 切片包含该索引位置沿内轴方向的所有连续数据
- 支持 batch_dims 机制：前 batch_dims 维为批量维度，与 indices 前 batch_dims 一一对应
- 支持负索引（可选）：`negative_index_support=True` 时，负索引自动映射为 `index + x.shape[axis]`

### 2.4 典型场景示例

输入：

- x shape = [B, C, H, W]
- axis = 1（通道维度）
- indices shape = [B, K]

输出 shape = [B, K, H, W]

表示：对每个 batch，选取 K 个通道的特征图切片。

------

## 3. 算子接口定义

### 3.1 Python 对外接口

```
def triton_gather(
    x: torch.Tensor,
    indices: torch.Tensor,
    axis: int,
    batch_dims: int = 0,
    negative_index_support: bool = False
) -> torch.Tensor:
    """
    沿指定轴 axis 根据索引提取切片数据

    参数：
        x: 输入 ND 张量
        indices: 索引表张量，取值范围 [0, x.shape[axis])
        axis: 执行 gather 的维度轴
        batch_dims: 前 batch_dims 维为批量匹配维度，默认 0
        negative_index_support: 是否支持负索引，默认 False

    返回：
        gather 结果 ND 张量
    """
```

### 3.2 参数约束

1. `x` 与 `indices` 必须在同一 Ascend NPU 设备
2. `axis ∈ [0, x.dim()-1]`
3. `batch_dims ≤ min(x.dim(), indices.dim())`
4. `indices` 数据类型必须为整数类型（int32/int64）
5. 输出数据类型与输入 `x` 一致

------

## 4. 实现原理

### 4.1 维度变换与切分

1. 将输入 x 做逻辑 reshape：

   - outer = 外轴乘积（并行粒度）
   - gather_dim = x.shape[axis]
   - inner = 内轴乘积（连续访存粒度）



2. 等效视图：`x.view(outer, gather_dim, inner)`

### 4.2 并行策略

- **Grid 并行维度**：使用 outer 维度启动 grid，每个外轴独立并行执行
- **Block 切分**：inner 维度按硬件 Block 大小切块，提升局部性与带宽利用率
- **循环读取**：对每个索引 index，循环读取 `(outer_idx, index, :)` 整块数据写入输出

### 4.3 内存布局

- 输入 / 输出均按连续内存布局处理
- 内轴连续读取，最大化 Ascend 芯片访存效率
- 输出按 indices 顺序拼接，保证与 Ascend C 行为一致

------

## 5. 输出 Shape 推导规则

设：

- x shape = [B0, B1, ..., Bb, D, ...]
- indices shape = [B0, B1, ..., Bb, I1, I2, ..., Ik]
- batch_dims = b

输出 shape 为：

```
[B0, B1, ..., Bb] + indices.shape[b:] + x.shape[axis+1:]
```

------

## 6. 支持规格与约束

### 6.1 支持数据类型

- 浮点：float32、float16
- 有符号整数：int8、int16、int32
- 无符号整数：uint8、uint16、uint32

### 6.2 维度约束

- 输入维度支持 1D ~ 5D
- axis 范围：`0 ≤ axis < x.dim()`
- batch_dims ≤ 2（工程常用范围）
- indices 维度 ≤ 5D

### 6.3 精度与性能

- 精度标准：0（与 Ascend C 实现 bit 完全一致）
- 性能标准：≥ 0.9 × Ascend C 实现
- 带宽利用率不低于同规格 Ascend C 算子

------

## 7. 异常处理

表格

|        异常场景         |           抛出异常           |
| :---------------------: | :--------------------------: |
|    不支持的数据类型     | TypeError: Invalid dtype xxx |
|        axis 越界        |          IndexError          |
|    batch_dims 不合法    |          ValueError          |
| x 与 indices 设备不匹配 |         RuntimeError         |
|   indices 非整数类型    |          TypeError           |

------

## 8. 测试用例设计

### 8.1 参数范围

```
SHAPE_SIZE = [1, 2, 3, 4]               # 维度数量
SHAPE_DIM_MIN = [1,]       # 各维度最小尺寸
SHAPE_DIM_MAX = [150,]   # 各维度最大尺寸
DTYPES = [torch.int32, torch.float16, torch.int8]
SEEDS = [123]
```

### 8.2 用例生成方式

使用 `itertools.product` 对维度数、维度范围、dtype、seed 全组合生成。

### 8.3 总用例数

**总用例数 = (1+2+3+4) × 1 × 1 × 3 × 1 + 2 = 32**

### 8.4 测试比对方式

- 对比基准：torch.index_select/ Ascend C 官方实现
- 比对方法：`torch.allclose(..., atol=0, rtol=0)`
- 性能比对：平均带宽 / 平均延时 ≥ 0.9 × 基准

------

## 9. 交付物清单

1. `kernel/gather.py`：Triton 内核实现
2. `tests/test_gather.py`：pytest 自动化测试
3. 本设计文档 `Gather_算子设计文档.md`
4. 测试报告、精度 / 性能对比表
