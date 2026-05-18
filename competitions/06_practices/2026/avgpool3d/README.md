# AvgPool3D 算子详细设计文档

------

## 1. 基本信息

| 项目 | 内容 |
| :----------: | :----------------------------------------------------------: |
| 算子名称 | AvgPool3D |
| 算子功能 | 对 5D 张量 (N, C, D, H, W) 沿空间三维 (D, H, W) 做窗口算术平均 |
| 实现语言 | Triton DSL + Python 封装（GPU / NPU 共用单文件） |
| 运行环境 | NPU: Ascend PyTorch + Triton-Ascend；GPU: PyTorch + Triton (CUDA)；同一 kernel 通过 `input.device` 自动分发 |
| 支持数据类型 | float32 |
| 精度要求 | 与 PyTorch `F.avg_pool3d` (cuDNN / CANN) 对齐，`rtol=1e-4, atol=1e-5` |
| 性能要求 | 不低于 PyTorch 原生实现性能的 0.5 倍 (大 shape) |

------

## 2. 功能详细描述

### 2.1 核心功能

AvgPool3D 算子在 5D 输入张量的空间三维上滑动池化窗口，**对窗口覆盖区域取算术平均值**作为输出元素。常用于 3D 卷积网络中的特征下采样，典型应用包括视频理解、医学影像（CT / MRI）等三维数据处理。

数学定义（`count_include_pad=True` 口径，除数恒为 K_D × K_H × K_W）：

```
output[n, c, d, h, w] = (1 / (KD*KH*KW)) *
    sum over (i in [0, KD), j in [0, KH), k in [0, KW)):
        input[n, c, d*SD+i-PD, h*SH+j-PH, w*SW+k-PW]
```

输入 padding 区域用 0 填充。

### 2.2 维度语义

设输入 `x` shape = `(N, C, D, H, W)`：

- **batch / channel 维 (N, C)**：与池化无关，逐元素独立并行
- **空间池化维 (D, H, W)**：分别按 `(KD, KH, KW)` 窗口、`(SD, SH, SW)` 步长、`(PD, PH, PW)` 填充滑动
- 输出 shape `(N, C, OD, OH, OW)`，N / C 不变

### 2.3 池化窗口行为

- 每个输出位置对应输入空间维上一个 `KD × KH × KW` 立方体窗口
- 窗口跨越 padding 区域时，padding 区按 0 参与平均
- 窗口可重叠（S < K）或不重叠（S = K）
- 不支持 `ceil_mode`、`divisor_override`、反向梯度（本次范围外）

### 2.4 典型场景示例

输入：

- x shape = `(8, 64, 32, 128, 128)`
- kernel_size = 3, stride = 2, padding = 1

输出 shape = `(8, 64, 16, 64, 64)`

表示：在 8×64 个特征图上做带 padding 的 3×3×3 平均池化，空间维下采样 2×。

------

## 3. 算子接口定义

### 3.1 Python 对外接口

```python
def avg_pool3d_triton(
    input_tensor: torch.Tensor,
    kernel_size,                    # int 或 (KD, KH, KW)
    stride=None,                    # int 或 (SD, SH, SW)，None 时等于 kernel_size
    padding=0,                      # int 或 (PD, PH, PW)
) -> torch.Tensor:
    """
    对 5D 输入张量做 3D 平均池化

    参数：
        input_tensor: 5D 张量 (N, C, D, H, W), float32, contiguous
        kernel_size: 池化窗口大小, int 表示三维相同
        stride:      窗口步长, None 表示等于 kernel_size
        padding:     边界 zero-padding, int 表示三维相同

    返回：
        池化结果 5D 张量 (N, C, OD, OH, OW)
    """
```

GPU 与 NPU 共用同一 import 路径，由 `input_tensor.device` 自动分发：

```python
from kernel.avgpool3d import avg_pool3d_triton           # GPU / NPU 共用
```

### 3.2 参数约束

1. `input_tensor` 必须是 5D、contiguous、float32
2. `input_tensor` 必须位于对应设备 (cuda 或 npu)
3. `kernel_size`、`stride`、`padding` 取 int 或长度为 3 的 tuple
4. `padding < kernel_size`（PyTorch 同约束）
5. 输出张量 dtype、device 与输入一致

------

## 4. 实现原理

GPU / NPU 共用同一份 kernel 与 launch 逻辑（`kernel/avgpool3d.py`），由 PyTorch 按 `input.device` 自动派发到 CUDA 或 NPU 后端编译。设计思路完全围绕 NPU AI Core 的"静态均分 + 行粒度向量化"范式展开，在 GPU 上保持可运行但不追求极致性能。

### 4.1 切分策略：行粒度 + 静态均分

- 任务粒度：一个"行" = 一个 `(n, c, od, oh)`，包含 OW 个连续输出元素
- 总行数 = `N * C * OD * OH`，host 端**精确均分**到 `NUM_AI_CORE` 份
  - `rows_per_core = ceil(total_rows / NUM_AI_CORE)`
- grid = `(NUM_AI_CORE,)`，1D launch
- 每个 program 串行处理 `rows_per_core` 行；**一行一次性向量化算完**（`tl.arange(0, BLOCK_OW)` + `ow_mask`），不再二次拆 W 块

`NUM_AI_CORE` 默认 40（NPU 910B 标配），可通过环境变量 `AVGPOOL3D_NUM_AI_CORE` 覆盖以适配 910B3、A100 等不同型号。GPU 沿用同一常量是有意为之——换 SM 数差异调优会迫使 host 端做 device-specific 分支，与"统一代码"的目标冲突。

### 4.2 BLOCK_OW 静态确定，无 autotune

向量宽度 `BLOCK_OW = next_pow2(OW)`，host 端直接算好以 `tl.constexpr` 传入：

- 测试集 `OW ≤ 80`，`BLOCK_OW ≤ 128`，单行向量完全 fit NPU UB / GPU SRAM
- 去除 autotune 的搜索 / 缓存开销，编译产物唯一
- `rows_per_core` 由 host 精确算出，不需要任何上界估计

### 4.3 内存布局与向量化

- 输入 / 输出 NCDHW contiguous，W 维 stride=1，最内连续 → coalesced load/store
- W 维通过 `tl.arange(0, BLOCK_OW)` 向量化
- 池化窗口 `K_D × K_H × K_W` 三层 `tl.static_range` 完全展开，fp32 累加

### 4.4 边界处理 (Approach B)

Padding 在 host 侧用 `F.pad` 预填充，kernel 内不再做边界检查，地址计算极简。两类越界用 mask 兜底：

- 行内尾部越界 W → `ow_mask = ow_vec < OW`
- 尾部 core 多算的越界行 → `row_mask = row_idx < total_rows`

`tl.load` / `tl.store` 都用 `mask=ow_mask & row_mask` 双向屏蔽。

### 4.5 关键实现细节

- **`KD/KH/KW` 标记 `tl.constexpr`**：让编译器（Triton CUDA / Triton-Ascend）完全 unroll 三层池化窗口循环
- **`in_base` 提到内层循环外**：当前 `(n, c)` 在 input 中的偏移基址只算一次，三层池化窗口内层只在它上面叠加 `(d, h, w)` 偏移
- **stride 部分 int64 转换**：`in_stride_n.to(tl.int64) + in_stride_c.to(tl.int64)` 防止大 shape 下 `N*C*D*H*W` 索引溢出 int32

### 4.6 GPU / NPU 行为差异说明

代码完全统一，差异仅在编译产物与执行模型层面：

| 维度 | GPU (Triton + CUDA) | NPU (Triton-Ascend) |
| :---: | :---: | :---: |
| Launch grid | 1D `(NUM_AI_CORE,)`（同 NPU） | 1D `(NUM_AI_CORE,)` |
| 调度 | grid 较小（默认 40），SM 利用率不足，**性能不如传统 2D tile**，是为了代码统一付出的代价 | 与 AI Core 数 1:1 对齐，静态均分匹配硬件 |
| 编译后端 | nvcc / ptx | CANN / DaVinci |
| 向量化粒度 | 单行 `[BLOCK_OW]`（GPU 上 H 维未做 broadcast，是已知次优） | 单行 `[BLOCK_OW]`，匹配 NPU 单核标量+向量混合模型 |

------

## 5. 输出 Shape 推导规则

设输入 `x` shape = `(N, C, D, H, W)`，参数 `(KD, KH, KW)`、`(SD, SH, SW)`、`(PD, PH, PW)`：

```
OD = (D + 2*PD - KD) // SD + 1
OH = (H + 2*PH - KH) // SH + 1
OW = (W + 2*PW - KW) // SW + 1

output shape = (N, C, OD, OH, OW)
```

向下取整（`floor`），与 PyTorch `count_include_pad=True, ceil_mode=False` 行为一致。

------

## 6. 支持规格与约束

### 6.1 支持数据类型

- 浮点：float32

> fp16 / bf16 当前未支持。后续若扩展，累加器仍保持 fp32 以避免精度损失。

### 6.2 维度约束

- 输入维度固定 5D `(N, C, D, H, W)`
- `kernel_size`、`stride`、`padding` 取值范围：
  - `K ∈ [1, min(D+2P, H+2P, W+2P)]`
  - `S ≥ 1`
  - `0 ≤ P < K`
- 测试覆盖范围：
  - N ∈ [1, 8]
  - C ∈ [3, 64]
  - D ∈ [4, 32]
  - H, W ∈ [8, 128]
  - 含 2 的幂次维度与非整除维度（验证 tile 尾部 mask）

### 6.3 精度与性能

- **精度标准**：`torch.testing.assert_close(rtol=1e-4, atol=1e-5)`，与 PyTorch `F.avg_pool3d` 对齐
- **性能标准**：
  - GPU：大 shape 上 ≥ 0.5 × PyTorch (cuDNN)
  - NPU：dense pool (S=1) 场景 ≥ 0.5 × PyTorch；stride ≥ 2 场景作为后续优化方向

------

## 7. 异常处理

| 异常场景 | 抛出异常 |
| :---: | :---: |
| 输入维度不为 5D | RuntimeError (PyTorch reshape/view 失败) |
| 输入 dtype 不为 float32 | 当前未显式校验，依赖下游报错 |
| 输入设备与 kernel 不匹配 (CUDA 调 NPU 等) | RuntimeError |
| `padding ≥ kernel_size` | 输出 shape 计算结果非法，由 `torch.empty` 报错 |
| `kernel_size` / `stride` / `padding` 非 int 也非长度 3 tuple | TypeError (`_triple` 解包失败) |
| NPU 环境未安装 `torch_npu` | kernel 模块顶层 `try/except` 静默吞掉；只有当 `input.device.type == 'npu'` 时才会真正触发后端报错 |

------

## 8. 测试用例设计

### 8.1 参数集合

测试用例集中在 `tests/test_avgpool3d.py` 顶部的 `TEST_SHAPES` 中（GPU / NPU 共用，根据环境自动选 device），包含两类：

**A. 2 的幂次维度（常规对齐场景）：**

```
(8, 64, 32, 128, 128, K=3, S=2, P=1)
(4, 32, 32, 128, 128, K=3, S=2, P=1)
(4, 16, 16,  64,  64, K=3, S=2, P=1)
(2, 16, 16,  64,  64, K=2, S=2, P=0)
(2,  8,  8,  32,  32, K=3, S=2, P=1)
(2,  3,  8,  16,  16, K=2, S=2, P=0)
(1,  3,  4,   8,   8, K=2, S=2, P=0)
```

**B. 非 2 幂次维度（验证 tile 尾部 mask）：**

```
(3, 17, 11, 37, 53, K=3, S=2, P=1)
(2,  7, 13, 45, 79, K=3, S=1, P=1)   # dense pool
(5, 13,  9, 50, 50, K=2, S=2, P=0)
(1, 11,  7, 23, 41, K=3, S=2, P=1)
(2,  5, 15, 33, 33, K=3, S=3, P=0)   # 不重叠
```

### 8.2 用例生成方式

显式枚举（共 12 组），覆盖：

- kernel/stride/padding 组合：`K=2,S=2,P=0` / `K=3,S=2,P=1` / `K=3,S=1,P=1` / `K=3,S=3,P=0`
- shape 大小：从 `(1,3,4,8,8)` 到 `(8,64,32,128,128)`
- 整除性：含整除与非整除两类，验证 tile 尾部 mask 路径

### 8.3 总用例数

每个 shape 贡献 1 个精度用例 + 1 个性能用例：

**总用例数 = 12 × 2 = 24**（GPU 与 NPU 各跑一次）

### 8.4 测试比对方式

- **对比基准**：`torch.nn.functional.avg_pool3d`（GPU 走 cuDNN，NPU 走 CANN）
- **精度比对**：`torch.testing.assert_close(triton_out, torch_out, rtol=1e-4, atol=1e-5)`
- **性能比对**：
  - 计时方式：`torch.cuda.Event` (GPU) / `torch.npu.Event` (NPU)
  - warmup = 20 iters，timed = 100 iters
  - 报告 Torch ms / Triton ms / Speedup

### 8.5 测试运行方式

```bash
# 当前路径 pr/

# 精度 (device 自动选: NPU 优先, 否则 CUDA)
pytest tests/test_avgpool3d.py -v

# 性能 (打印 ms / speedup)
pytest tests/test_avgpool3d.py -m perf -v -s

# 不同昇腾型号覆盖 AI Core 数量
AVGPOOL3D_NUM_AI_CORE=24 pytest tests/test_avgpool3d.py -v
```

------

## 9. 交付物清单

### 9.1 代码文件

```
pr/
├── README.md                             # 本设计文档
├── kernel/
│   ├── __init__.py
│   └── avgpool3d.py                      # GPU / NPU 共用 Triton 实现
└── tests/
    ├── __init__.py
    └── test_avgpool3d.py                 # GPU / NPU 共用精度 + 性能 UT
```

### 9.2 关键设计决策

1. **GPU / NPU 分文件**：两端实现策略差异大（3D grid + 2D tile vs 1D grid + 行粒度均分），分文件比统一接口更清晰
2. **NPU 端保留 Approach B 与 GPU 一致**：host F.pad 预填充，避免 kernel 内边界检查的复杂度
3. **NPU 端 `KD/KH/KW` 改为 `tl.constexpr`**：让 Triton-Ascend 编译器完全 unroll 池化窗口循环
4. **NPU 端去掉 autotune**：`BLOCK_OW = next_pow2(OW)` 在 host 直接确定，`rows_per_core` 精确均分到 AI Core，无需搜索

### 9.3 已知限制与后续优化方向

| 项 | 当前状态 | 后续方向 |
| :---: | :---: | :---: |
| dtype 支持 | 仅 fp32 | 扩展 fp16 / bf16，accumulator 保持 fp32 |
| 大 OW 支持 | `BLOCK_OW = next_pow2(OW)` 单行向量化，OW 过大可能超 UB | 引入 W 维二次切块（保留行粒度，行内多块） |
| GPU 小 shape 性能 | launch overhead 主导 | 阈值切换到标量 fallback kernel |
| 反向算子 | 不支持 | 后续按需补 |
| 布局 | 仅 NCDHW | 评估 NDHWC (channel last) |
