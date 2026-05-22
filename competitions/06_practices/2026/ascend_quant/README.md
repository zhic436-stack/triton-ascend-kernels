# AscendQuant 算子详细设计文档

------

## 1. 基本信息

|     项目     |                             内容                             |
| :----------: | :----------------------------------------------------------: |
|   算子名称   |                         AscendQuant                          |
|   算子功能   |   对浮点张量进行定点量化（per-tensor / per-channel），支持 INT8、UINT8、INT32 输出 |
|   实现语言   |                   Triton DSL + Python 封装                   |
|   运行环境   |                Ascend PyTorch + Triton-Ascend                |
| 支持输入类型 |            float16, float32, bfloat16                         |
| 支持输出类型 |              int8, uint8, int32                               |
|   精度要求   |  与 PyTorch(GPU)/Torch_npu(NPU) 结果完全一致（整数量化零误差）            |
|   性能要求   |             不低于 PyTorch 原生量化实现性能                    |

------

## 2. 功能详细描述

### 2.1 核心功能

AscendQuant 提供两类量化模式，将浮点张量映射到低精度整型表示，减少模型存储和计算开销。

**Per-tensor 量化**：对整个张量使用统一的 scale 和 zero_point 进行量化。

$$
Q(x) = \operatorname{clamp}\left(\operatorname{round}\left(\frac{x}{scale} + zero\_point\right), q_{min}, q_{max}\right)
$$

**Per-channel 量化**：沿指定轴（channel 维度）对每个通道使用独立的 scale 和 zero_point。

$$
Q(x_c) = \operatorname{clamp}\left(\operatorname{round}\left(\frac{x_c}{scale_c} + zp_c\right), q_{min}, q_{max}\right)
$$

### 2.2 舍入方式

采用 **Banker's rounding（round half to even）**，避免常规四舍五入产生的系统性偏差：

- 小数部分 < 0.5：向下舍入
- 小数部分 > 0.5：向上舍入
- 小数部分 == 0.5：向最近的偶数舍入（整数部分为奇数则入，为偶数则舍）

### 2.3 数据类型映射

| 目标类型 |  取值范围                | Tensor 类型  |
| :------: | :----------------------: | :----------: |
|   INT8   | [-128, 127]              |  torch.int8  |
|  UINT8   | [0, 255]                 | torch.uint8  |
|  INT32   | [-2147483648, 2147483647]| torch.int32  |

### 2.4 典型场景示例

- 权重量化：将 FP32 模型权重转为 INT8，减少 4 倍存储
- 激活量化：将激活值量化为 INT8/UINT8，加速推理计算
- 部分累加量化：将中间累加结果量化为 INT32，保证梯度精度

------

## 3. 算子接口定义

### 3.1 Python 对外接口

```
def quant_per_tensor(
    x: torch.Tensor,
    scale: float,
    zero_point: int,
    dst_type: str,
) -> torch.Tensor:
    """
    Per-tensor 量化

    参数：
        x:         输入浮点张量，支持 float16/float32/bfloat16
        scale:     缩放因子标量
        zero_point: 零点标量
        dst_type:  目标量化类型，支持 "INT8"、"UINT8"、"INT32"

    返回：
        y: 量化后的张量，shape 与 x 相同，dtype 由 dst_type 决定
    """
```

```
def quant_per_channel(
    x: torch.Tensor,
    scales: torch.Tensor,
    zero_points: torch.Tensor,
    dst_type: str,
    axis: int,
) -> torch.Tensor:
    """
    Per-channel 量化

    参数：
        x:          输入浮点张量，支持 float16/float32/bfloat16
        scales:     1D 缩放因子张量，长度等于 x.shape[axis]
        zero_points: 1D 零点张量，长度与 scales 相同
        dst_type:   目标量化类型，支持 "INT8"、"UINT8"、"INT32"
        axis:       量化轴，支持负索引

    返回：
        y: 量化后的张量，shape 与 x 相同，dtype 由 dst_type 决定
    """
```

### 3.2 参数约束

1. `x` 与 `scales`/`zero_points` 必须在同一设备（GPU/NPU）
2. `scales` 和 `zero_points` 必须为 1D 张量，长度等于 `x.shape[axis]`
3. `scales` 与 `zero_points` 长度必须相等
4. `axis` 支持负索引，经规范化后必须在 `[0, x.ndim)` 范围内
5. 输入张量将内部转为 contiguous，以保证索引计算的正确性

------

## 4. 实现原理

### 4.1 维度变换

- **Per-tensor 量化**：将输入展平为 1D 处理，计算完成后 reshape 回原始 shape
- **Per-channel 量化**：通过 `axis_stride`（`x.stride()[axis]`）计算每个元素所属的 channel 索引，无需显式变换维度

### 4.2 并行策略

- **Grid 并行维度**：按总元素数 `n_elements` 划分 block，每个 block 独立处理
- **Block 切分**：每个 block 处理 `BLOCK_SIZE` 个连续元素
  - Per-channel 模式下，每个元素通过 `(offset // axis_stride) % axis_length` 查找对应的 scale/zp
- **BLOCK_SIZE 确定**：
  - Ascend NPU：固定 2048
  - GPU/CUDA：`min(65536 // element_size, max(BLOCK_SIZE, 64))`，保证单 block 约 64KB
- **num_warps**：`min(max(BLOCK_SIZE // 256, 1), 8)`，根据 BLOCK_SIZE 自动选取

### 4.3 内存布局

- 输入张量读取后转为 float32 计算，避免精度损失
- Per-channel 模式下，scale 和 zero_point 按 channel 索引随机访问
- 输出按连续行存储，与输入 shape 一致

### 4.4 量化计算流程

1. 加载浮点输入，转为 float32 计算
2. 除以 scale 并加上 zero_point：`val = x / scale + zp`
3. 应用 Banker's rounding：`rounded = round_half_to_even(val)`
4. 截断到目标类型范围：`quantized = clamp(rounded, q_min, q_max)`
5. 转为目标整型后写回

------

## 5. 输出 Shape 推导规则

设 x 原始 shape 为 `[d0, d1, ..., d_{k-1}]`，则：

- y 的 shape 与 x **完全相同**：`[d0, d1, ..., d_{k-1}]`
- y 的 dtype 由 `dst_type` 参数决定（int8 / uint8 / int32）

------

## 6. 支持规格与约束

### 6.1 支持数据类型

| 数据对象 |             支持数据类型             |
| :------: | :---------------------------------: |
|  x（输入）|    float16, float32, bfloat16      |
| y（输出） |    int8, uint8, int32              |
|  scale   | float（标量或 1D 张量，可转 float）|
| zero_point | int（标量或 1D 张量，支持 int*/float*） |

### 6.2 维度约束

- 输入支持任意维度（1D ~ ND）
- Per-channel 模式下，`axis` 必须在 `[0, ndim)` 范围内
- 空张量（含有 0 维的 shape）支持，返回空输出

### 6.3 精度与性能

- 精度标准：Triton kernel 输出与以下参考实现逐一对比，量化结果整数值**完全一致**（`max_abs_err == 0`）：
  - **CPU Ground Truth**：预计算的 `.pt` 文件中的 `gt` 字段，由 `generate_test_data.py` 生成
  - **torch 原生量化**（GPU/CPU）：`torch.quantize_per_tensor` / `torch.quantize_per_channel` 的 `int_repr()` 结果
  - **torch_npu 量化**（NPU）：`torch_npu.npu_quantize`（`div_mode=True`），公式 `result = input / scales + zero_points` 与 Triton kernel 一致
- 性能标准：不低于 PyTorch 原生量化实现

------

## 7. 异常处理

|              异常场景              |      抛出异常      |
| :-------------------------------: | :----------------: |
| dst_type 不是 INT8/UINT8/INT32    |     ValueError     |
| Per-channel 下 scale 不是 1D 或长度不匹配 |     ValueError     |
| Per-channel 下 zero_point 不是 1D 或长度不匹配 |     ValueError     |
| axis 超出有效范围                  |     ValueError     |
| 输入为空（numel == 0）             |返回空张量（不抛异常）|

------

## 8. 测试用例设计

### 8.1 参数范围

```
# 常见形状（含边界）
COMMON_SHAPES = [
    (1,), (10,), (512,), (64, 64), (3, 224, 224),
    (128, 128, 128), (4, 3, 32, 32), (8, 64, 64, 3),
    (2, 3, 4, 5, 6), (0,), (0, 10), (0, 64, 64),
    (1, 1, 1, 1), (8, 2048, 4096),
]

# 数据量级
magnitudes = ["tiny", "small", "medium", "large", "huge", "mixed"]

# 目标量化类型
DST_TYPES = ["INT8", "UINT8", "INT32"]

# Per-channel 测试轴配置
channel_configs = [
    ((64, 128), 0), ((64, 128), 1),
    ((32, 32, 32), 1), ((8, 3, 64, 64), 3),
    ((4, 5, 6, 7), 2), ((8, 2048, 4096), 1),
]
```

### 8.2 用例生成方式

使用 `generate_test_data.py` 脚本生成测试数据，保存为 `.pt` 文件。包含：

1. **Per-tensor 常见形状**：全部常见形状 × 全部量级 × 全部目标类型（通过饱和截断筛选） — 随机饱和截断开关
2. **Per-tensor 随机形状**：30 个随机生成 shape × 3 种量级 × INT8/UINT8
3. **Per-channel 常见形状**：6 组 (shape, axis) 组合 × 3 种量级 × INT8/UINT8
4. **Per-channel 随机形状**：10 个随机 shape 及随机轴 × 2 种量级 × 全部目标类型

### 8.3 总用例数

**预估用例数**: 约 300-500 个（受随机数和形状大小动态筛选影响）

### 8.4 测试比对方式

测试采用多参考实现对比策略，Triton kernel 输出与以下参考逐一比较：

| 参考实现 | 说明 | 运行设备 |
| :------: | :--- | :------: |
| CPU Ground Truth | `.pt` 文件中预计算的 `gt` 字段，作为首要基准 | CPU |
| torch 原生量化 | `torch.quantize_per_tensor` / `torch.quantize_per_channel` 的 `int_repr()` | GPU (cuda) 或 CPU |
| torch_npu 量化 | `torch_npu.npu_quantize`，`div_mode=True` | NPU |

- 精度指标：`max_abs_err` / `mean_abs_err` / `max_rel_err`
- 判定标准：与 CPU Ground Truth 对比，量化结果整数值**必须完全相等**（`max_abs_err == 0`）
- 参考实现（torch / torch_npu）的对比结果作为辅助参考，按 match / mismatch / error 统计并输出

### 8.5 数据量级定义

| 量级    | 取值范围                            | 说明                         |
| :------ | :--------------------------------- | :--------------------------- |
| tiny    | [-0.15, 0.15]                      | 极小值，测试量化死区         |
| small   | [-1.5, 1.5]                        | 常规小量级                   |
| medium  | [-90, 90]                          | 默认量级                     |
| large   | [-1e5, 1e5]                        | 大量级，测试饱和截断         |
| huge    | [-1e6, 1e6]                        | 极大量级，测试边界行为       |
| mixed   | 90% 小值 + 10% 离群点 (1e4~1e5)    | 混合分布，测试离群点处理     |

### 8.6 性能测试配置

（预留接口，当前支持通过 `benchmark_quantization` 对 per-tensor 进行延迟和带宽分析）

```
测试参数：repeat=100, warmup=10
度量指标：平均延迟 (ms)、访存带宽 (GB/s)
```

------

## 9. 交付物清单

1. `kernel/ascend_quant.py`：Triton 内核实现（含 `quant_per_tensor` / `quant_per_channel`）
2. `tests/generate_test_data.py`：测试数据生成脚本
3. `tests/test_ascend_quant.py`：pytest 自动化测试（含精度 + 性能基准）
4. 本设计文档 `README.md`
5. 测试报告、精度 / 性能对比表
