# AddRmsNormDynamicQuant（FP8）Triton 算子

Add + RMSNorm + DynamicQuant 三合一融合算子，量化输出支持两种标准 FP8 格式 **e4m3（float8_e4m3fn）** 与 **e5m2（float8_e5m2）**。
对标 CANN 的 `aclnnAddRmsNormDynamicQuant`（NPU 专用融合算子，通过融合三步避免中间结果 HBM 读写）。

------

## 1. 基本信息

|     项目     |                             内容                              |
| :----------: | :-----------------------------------------------------------: |
|   算子名称   |              AddRmsNormDynamicQuant（FP8）                    |
|   算子功能   |       Add → RMSNorm → per-token 动态量化（FP8 输出）          |
|   实现语言   |                    Triton DSL + Python 封装                   |
|   运行环境   |                 Ascend PyTorch + Triton-Ascend / GPU          |
| 输入数据类型 |              float16, bfloat16                                |
| 输出数据类型 |   y_quant: e4m3 / e5m2（1 byte，可选）；out_scale: float32    |
|   平台范围   |      NPU（Ascend）+ GPU（CUDA）                               |

------

## 2. 数学定义

```
x         = x1 + x2
y         = x * rsqrt(mean(x^2) + eps) * gamma
t         = y * smooth_scale            # 无 smooth_scale 时 t = y
out_scale = row_max(|t|) / FP8_MAX      # FP8_MAX 按量化格式取 (e4m3=448 / e5m2=57344)
y_quant   = to_fp8(t / out_scale)       # 前向量化，溢出饱和到 ±FP8_MAX
```

- 归一化沿**最后一维**（特征维 N）；out_scale 为 per-token（每行一个）。
- smooth 路径的被除数统一为 `t`（已乘 smooth_scale），保证 `dequant = to_fp32(y_quant)*out_scale ≈ t`。
- **双路量化**：同一个 y 用两组 smooth 产两路 FP8 输出与两路 scale，当前内核实现单路，双路为后续扩展。

------

## 2.1 FP8 量化格式（e4m3 / e5m2）

量化输出支持两种 OCP 标准 FP8 格式，由 `quant_dtype` 选择（`"e4m3"` / `"e5m2"`，默认 e4m3）。
`FP8_MAX` 由 `torch.finfo(dtype).max` 自动取，无需手填。

| 格式 | 指数/尾数 | FP8_MAX | 最小 normal | 动态范围 | 取舍 |
|------|-----------|---------|-------------|----------|------|
| **e4m3** (float8_e4m3fn) | 4 / 3 | **448** | 2^-6 ≈ 0.0156 | ~18 binades | 精度高、范围小（默认，激活量化常用） |
| **e5m2** (float8_e5m2)   | 5 / 2 | **57344** | 2^-14 ≈ 6e-5 | ~32 binades | 范围大、精度低（梯度/大动态范围） |

> 两者尾数位不同 → 量化相对步长不同（e4m3≈2^-3，e5m2≈2^-2），e5m2 反量化误差上限更大。

------

## 3. Python 接口

```python
def add_rms_norm_dynamic_quant(
    x1: torch.Tensor,                 # [..., N]
    x2: torch.Tensor,                 # [..., N]，与 x1 同 shape/dtype
    gamma: torch.Tensor,             # [N]
    eps: float = 1e-6,
    smooth_scale: Optional[torch.Tensor] = None,   # [N]
    quant_dtype=None,                # None(默认 e4m3) / "e4m3" / "e5m2" / torch fp8 dtype
    quant_max: Optional[float] = None,             # None 时按 dtype 自动取 finfo(dtype).max
    return_add: bool = False,        # 是否额外返回 x1+x2
) -> Tuple[torch.Tensor, torch.Tensor]:
    # 返回 (y_quant[..., N], out_scale[...])，return_add=True 时追加 x_add[..., N]
```

```python
# 选择量化格式
yq, scale = add_rms_norm_dynamic_quant(x1, x2, gamma, quant_dtype="e4m3")   # 默认
yq, scale = add_rms_norm_dynamic_quant(x1, x2, gamma, quant_dtype="e5m2")
```

------

## 4. 实现原理（针对昇腾优化）

- **分核 = 物理核数 + 核内跨步循环**（《Triton-Ascend 算子开发指南》核心建议）：
  NPU 上 `grid = (num_vectorcore,)`，核内 `for row in range(pid, M, num_core)` 跨步处理多行。
  避免 `grid=(M,)` 在 M≫物理核数（如 M=1024、核 ~48）时反复核启动/初始化的开销；
  非 NPU 退回 `grid=(M,)`，每行一个 program。
- **gamma / smooth 提到行循环外**：与行无关，每个核只从 GM 载一次，被该核负责的所有行复用，
  减少重复访存。
- **单 block 装行 + 单趟计算**：`BLOCK_SIZE = min(65536 // element_size, next_pow2(N))`，`N ≤ BLOCK_SIZE`；
  整行入 UB 后一次完成 Add → 平方和(rstd) → RMSNorm → row_max → 量化写回，中间一律 FP32。
- **尾轴对齐**：`BLOCK_SIZE` 为 2 的幂，天然满足 UB 对尾轴 32B 对齐要求。
- **全零行保护**：`out_scale=0` 时用安全除数，量化结果为 0，无 nan/inf。
- `num_warps = min(max(BLOCK_SIZE // 256, 1), 8)`。

> N 很大（fp32 工作集逼近 UB 上限，A2 为 192KB、开 double-buffer 后减半）时，单 block 装行会
> UB OVERFLOW。此时应改为核内对 N 再做 `BLOCK_SIZE` 内层分块的 **2 趟** Tiling（利用
> `rstd` 可从 row_max 中提出的性质，pass1 同时求 `Σx²` 与 `row_max(|x·γ·s|)`，pass2 再量化），
> 并配合 `@triton.autotune` 调 `BLOCK_SIZE`。当前实现面向常见 hidden(≤8192) 的单 block 路径。

------

## 5. 约束

| 约束项 | 条件 |
| ------ | ---- |
| x1/x2  | 同 shape、同 dtype ∈ {float16, bfloat16} |
| gamma / smooth_scale | dtype 必须与 x1 一致（float16 / bfloat16） |
| smooth_scale | 可选，长度 = N |
| 特征维 N | `N ≤ 65536 / element_size = 32768`（fp16/bf16 每元素 2B） |
| out_scale | 输出，固定 float32 |
| 设备   | x1/x2/gamma 同一设备 |

------

## 6. 文件清单

| 路径 | 说明 |
| ---- | ---- |
| `kernel/add_rms_norm_dynamic_quant.py` | Triton 内核 + Python 封装 |
| `tests/test_add_rms_norm_dynamic_quant.py` | 精度 / 边界 / 性能测试，含纯 torch 参考 |
| `readme.md` | 本文件（接口 + 设计） |

------

## 7. 运行

```bash
# 直接跑（精度 + 多维 + 边界 + 性能）
python tests/test_add_rms_norm_dynamic_quant.py

# 或 pytest
pytest tests/test_add_rms_norm_dynamic_quant.py -q

# 内核自检
python kernel/add_rms_norm_dynamic_quant.py
```

------

## 8. 参考实现（golden）说明

`tests/` 中的 `ref_add_rms_norm_dynamic_quant` 为**纯 torch 等价参考**，量化用与内核相同的
`.to(quant_dtype)` 强转。

**判据**：`out_scale`（fp32，不离散）直接比相对误差 `< 1e-2`；`y_quant`（fp8，离散）用
**档位距离 ≤ 1**（`fp8_level_distance`）—— 即 INT8「`|q_a − q_b| ≤ 1`」在 FP8 上的精确等价物：
把每个 fp8 值映射到全部可表示值排序后的**秩**，秩差 = 相差几个量化档。
不用「反量化相对误差 + max」是因为它在**近零元素**上会病态放大（0 与最小 subnormal 的取舍分歧
被极小分母放大成 ~100% 相对误差），在 e4m3 + smooth / 大 N 场景误杀；档位距离对幅值与近零都鲁棒。
