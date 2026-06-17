# Grouped MatMul 算子详细设计文档

------

## 1. 基本信息

|     项目     |                             内容                             |
| :----------: | :----------------------------------------------------------: |
|   算子名称   |                        Grouped MatMul                        |
|   算子功能   | 对多组独立矩阵乘（GEMM）进行融合计算，每组可拥有不同的 M、N、K 维度 |
|   实现语言   |                   Triton DSL + Python 封装                   |
|   运行环境   |                Ascend PyTorch + Triton-Ascend                |
| 支持数据类型 |         float32, float16, float8_e4m3fn, float8_e5m2         |
|   精度要求   |   与 PyTorch `torch.matmul` 逐组对比，max_abs_err 在容忍范围内（FP8 输入时以 FP16 matmul 为基准） |
|   性能要求   |          融合启动优于逐组分别启动 kernel 的总延迟              |

------

## 2. 功能详细描述

### 2.1 核心功能

Grouped MatMul 将多个独立的矩阵乘法运算合并为一次 kernel launch 执行，避免对每个小 GEMM 分别启动 kernel 带来的 launch 开销。每组 GEMM 可以拥有独立的 M、N、K 维度，所有组共享相同的 block 切分配置。

每组计算标准的矩阵乘法：

$$
C_i = A_i \times B_i \quad \text{其中 } A_i \in \mathbb{R}^{M_i \times K_i}, \; B_i \in \mathbb{R}^{K_i \times N_i}, \; C_i \in \mathbb{R}^{M_i \times N_i}
$$

### 2.2 典型场景

- **Moe（Mixture of Experts）路由计算**：不同 expert 的 FFN 层具有不同的 batch size，合并为 grouped GEMM 统一计算
- **多 batch 推理**：不同请求的 beam search 或解码阶段需要不同大小的矩阵乘
- **小 GEMM 合并**：多个小尺寸矩阵乘合并发射，减少 kernel launch 次数，提高 Ascend NPU 利用率

### 2.3 算子计算流程

1. **Host 端预处理**：收集每组 A、B 矩阵的元数据（指针、维度、leading dimension）
2. **Tile 映射构建**：将每组 GEMM 按 BLOCK_SIZE_M × BLOCK_SIZE_N 切分为 tile，建立 tile → group_idx 的映射表
3. **Kernel 单次启动**：以总 tile 数为 grid 维度启动 kernel
4. **Kernel 内查表**：每个 tile 通过 program_id 查表确定所属的 GEMM 组
5. **GEMM 计算**：加载对应组的 A、B 分块，执行 tl.dot 累加（强制 FP32 累加保证精度）
6. **结果写回**：将计算结果写回对应组的 C 矩阵

------

## 3. 算子接口定义

### 3.1 Python 对外接口

```
def group_gemm_fn(
    group_A: List[torch.Tensor],
    group_B: List[torch.Tensor],
) -> List[torch.Tensor]:
    """
    Grouped MatMul 融合计算

    参数：
        group_A: 输入 A 矩阵列表，每个元素为 [M, K] 张量
        group_B: 输入 B 矩阵列表，每个元素为 [K, N] 张量

    返回：
        group_C: 输出 C 矩阵列表，每个元素为 [M, N] 张量
                 FP32/FP16 输入时输出与输入同类型
                 FP8 输入时输出为 FP16（FP8 精度不足以存储累加结果）
    """
```

### 3.2 参数约束

1. `group_A` 和 `group_B` 长度必须相等，且 **一一对应**
2. 所有 A、B 矩阵必须在同一 Ascend NPU 设备
3. 每组 `A[i].shape[1] == B[i].shape[0]`（K 维度匹配）
4. 组内所有 A 矩阵 dtype 一致，所有 B 矩阵 dtype 一致，且 A、B dtype 相同
5. 支持 float32、float16、float8_e4m3fn、float8_e5m2
6. FP8 输入时，Kernel 内部以 FP32 累加，输出为 FP16

------

## 4. 实现原理

### 4.1 Tile 调度策略

核心思路是将所有 GEMM 的 tile 平铺到一个全局 grid 中，通过查表实现 tile → GEMM 的映射：

1. 对第 i 组 GEMM，计算 tile 数量：`num_tiles_i = ceil(M_i / BM) × ceil(N_i / BN)`
2. 构建 `tile_to_gemm_idx` 数组，长度为 `sum(num_tiles_i)`，每个元素记录该 tile 所属的 GEMM 索引
3. 构建 `tile_offsets` 数组，记录每组 GEMM 的 tile 起始偏移量
4. Kernel 内通过 `pid = tl.program_id(0)` 查表得到 `g = tile_to_gemm_idx[pid]`
5. 计算组内 tile 编号：`tile_idx_in_g = pid - tile_offsets[g]`
6. 反解 M、N 方向坐标：`mi = tile_idx // num_n_tiles`、`ni = tile_idx % num_n_tiles`

### 4.2 并行策略

- **Grid 并行维度**：1D grid，总维度为所有 GEMM 的总 tile 数
- **Block 切分**：每组 GEMM 内按 BLOCK_SIZE_M × BLOCK_SIZE_N × BLOCK_SIZE_K 分块
  - M、N 方向 tile 化并行计算
  - K 方向循环累加
- **Block 配置**：`BLOCK_SIZE_M=32, BLOCK_SIZE_N=32`，`BLOCK_SIZE_K` 按数据类型自适应调整（FP32/FP16 为 64，FP8 为 128 以提高吞吐）
- **num_warps**：由 Triton 编译器根据 block 大小自动选取

### 4.3 内存布局

- 各组 A、B、C 矩阵独立连续存储于设备显存
- 元数据（指针地址、维度、leading dimension）预置于设备数组，kernel 内按组索引加载
- Tile 映射表（tile_to_gemm_idx）和设备数组（gemm_sizes、lds、tile_offsets）在 Host 端构建后传输到设备

### 4.4 数据类型处理

采用单一 kernel 配合编译期 `DTYPE` / `DTYPE_OUT` 常量实现多数据类型支持：

|  DTYPE  |  输入指针类型  |  DTYPE_OUT  |  输出指针类型  | 累加器类型 |  输出转换  |
| :-----: | :------------: | :---------: | :------------: | :--------: | :--------: |
| D_FP32  |  tl.float32    |  D_FP32     |  tl.float32    | tl.float32 |  无需转换  |
| D_FP16  |  tl.float16    |  D_FP16     |  tl.float16    | tl.float32 | acc.to(tl.float16) |
| D_FP8E4 |  tl.float8e4nv |  D_FP16     |  tl.float16    | tl.float32 | acc.to(tl.float16) |
| D_FP8E5 |  tl.float8e5   |  D_FP16     |  tl.float16    | tl.float32 | acc.to(tl.float16) |

- **累加器统一使用 FP32**：无论输入是何种类型，内部累加均在 FP32 上进行，避免低精度累加损失
- **FP8 输入时输出为 FP16**：FP8 精度不足以存储累加结果，因此输出类型为 FP16
- **FP8 输入时 BLOCK_SIZE_K=128**：FP8 数据量小，用更大的 K 分块提高计算吞吐
- Host 端根据输入 dtype 自动选择对应的 `DTYPE` 和 `DTYPE_OUT` 编译参数

### 4.5 边界处理

- 当 M、N、K 维度不是 block size 的整数倍时，通过 tl.load 的 mask 参数和 `other=0.0` 处理越界
- K 循环中同时使用 `valid_k` mask 过滤 A 和 B 的越界读取
- 写回 C 矩阵时使用 mask 过滤越界位置

------

## 5. 输出 Shape 推导规则

设第 i 组输入 shape 为 `A_i: [M_i, K_i]`、`B_i: [K_i, N_i]`，则：

- `C_i` 的 shape 为 `[M_i, N_i]`
- `C_i` 的 dtype：FP32/FP16 输入时与输入相同，FP8 输入时强制为 FP16

------

## 6. 支持规格与约束

### 6.1 支持数据类型

|  数据对象  |                     支持数据类型                     |
| :-------: | :-------------------------------------------------: |
|   A / B   | float32, float16, float8_e4m3fn, float8_e5m2        |
|     C     | float32, float16（FP8 输入时输出强制为 FP16）         |
|  累加器   |                   float32（强制）                      |

### 6.2 维度约束

- 每组 A 必须为 2D `[M, K]`，B 必须为 2D `[K, N]`
- 各组 M、N、K 可独立选择，无上限约束（受设备显存限制）
- block size 默认 M=32、N=32、K=64，非对齐维度自动 mask 处理

### 6.3 精度与性能

- 精度标准：与 `torch.matmul` 逐组对比（FP8 以 FP16 matmul 为基准）
  - float32：`max_abs_err < 1e-3`
  - float16：`max_abs_err < 0.5`
  - float8_e4m3fn / float8_e5m2：`max_abs_err < 1.0`
- 性能标准：融合启动优于逐组分别 `torch.matmul` 或逐组启动 Triton kernel 的总延迟

------

## 7. 异常处理

|              异常场景              |      抛出异常      |
| :-------------------------------: | :----------------: |
| group_A 与 group_B 长度不匹配      |    AssertionError  |
| 输入不支持的 dtype（非 FP32/FP16/FP8） |    AssertionError  |
| 组内 A 与 B 的 K 维度不匹配        | 运行时 shape 不匹配 |
| A、B 矩阵不在同一设备              | 运行时设备不匹配    |

------

## 8. 测试用例设计

### 8.1 测试分类

测试覆盖以下类别：

```
[Category 1] 基础功能测试        — 小矩阵常规组合
[Category 2] Group Size 测试     — 组数 1 / 3 / 5 / 10
[Category 3] 奇数 Shape 测试     — M/N/K 均为奇数，非 block size 对齐
[Category 4] 极端 Shape 测试     — 向量内积 (1xK × Kx1)、外积 (Mx1 × 1xN)、瘦高×矮胖
[Category 5] 特殊矩阵测试         — 单位矩阵、全1、全0、稀疏矩阵
[Category 6] 数值范围测试         — 小数值 (-2~2)、大数值 (接近 FP16 上限)
[Category 7] 极小 K 维度测试     — K=1 外积场景
[Category 8] 混合 Shape 压力测试  — 多种 shape/数值类型混合
```

### 8.2 矩阵生成方式

|  生成模式   |                    说明                     |
| :---------: | :----------------------------------------: |
|   random    |            均匀随机 [0, 1)                  |
|   zeros     |                全零矩阵                     |
|   ones      |                全一矩阵                     |
|  identity   |             单位矩阵（近似）                  |
|   small     |          整数值 [-2, 2] 范围                 |
|   large     |  FP32: ±1000 范围 / FP16: ±100 范围         |
|   sparse    |           90% 元素为 0 的稀疏矩阵            |

### 8.3 数据类型与精度容忍度

|     dtype      |  atol  |                    说明                     |
| :------------: | :----: | :----------------------------------------: |
|    float32     |  1e-3  |               高精度浮点标准                |
|    float16     |  0.5   |             半精度浮点容忍误差              |
| float8_e4m3fn  |  1.0   |  FP8 格式精度有限，以 FP16 matmul 为基准    |
| float8_e5m2    |  1.0   |  FP8 格式精度有限，以 FP16 matmul 为基准    |

> **FP8 测试说明**：PyTorch 不支持 FP8 格式的 `torch.matmul`，因此 FP8 测试的参考结果由输入先转为 FP16 再用 `torch.matmul` 计算得到。FP8 输入矩阵先生成为 FP16 再 `.to(dtype)` 转换，确保数据可落入 FP8 的表示范围。

### 8.4 测试比对方式

- 精度比对基准：`torch.matmul` 逐组计算结果
- 精度指标：`max_abs_err` / `mean_abs_err`
- 比对时将 Triton 输出和基准均转为 float32 比较，避免 dtype 转换误差影响判定

### 8.5 总用例数

**预估用例数**: 约 100-160 个（8 类测试 × 4 种 dtype，受随机生成和组合影响）

------

## 9. 交付物清单

1. `kernel/grouped_matmul.py`：Triton 内核实现（含 `group_gemm_fn` Host wrapper + 统一 kernel，支持 FP32/FP16/FP8E4/FP8E5 四种数据类型）
2. `tests/test_grouped_matmul.py`：pytest 自动化测试（含 8 类精度测试 × 4 种 dtype + 多种数值模式）
3. 本设计文档 `README.md`
4. 测试报告、精度 / 性能对比表
