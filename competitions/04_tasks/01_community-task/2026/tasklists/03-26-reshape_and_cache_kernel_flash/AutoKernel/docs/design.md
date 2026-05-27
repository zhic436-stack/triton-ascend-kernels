# reshape_and_cache_kernel_flash 算子设计方案

## 需求分析

### reshape_and_cache_kernel_flash 算子现状分析

vLLM 社区 GPU 版 Triton 实现的 `reshape_and_cache_kernel_flash` 算子用于将推理过程中新生成的 Key/Value 数据写入分页 KV Cache 中。该算子是 vLLM v1 Attention 机制的关键组件，负责将形状为 `[num_tokens, num_heads, head_size]` 的 Key/Value Tensor 重新映射到形状为 `[num_blocks, block_size, num_heads, head_size]` 的分页缓存中。

当前 GPU 版本支持的能力：
- 支持 Head-Major 和 Non-Head-Major 两种缓存布局
- 支持 FP8 量化 KV Cache
- 支持 padding token 跳过（slot_idx < 0）
- 使用 TILE_SIZE 进行数据分块处理

### 算子数学原理

本算子实现 **PagedAttention KV Cache 写入** 的地址映射逻辑。其核心是一个分页（Paged）散写操作，将线性排列的 token 数据按 slot_mapping 映射到分块缓存的物理位置。

**符号定义**

| 符号 | 含义 |
|------|------|
| T | num_tokens，当前 batch 中待写入的 token 数 |
| H | num_heads，注意力头数 |
| D | head_size，每个头的维度 |
| B | block_size，每个 cache 物理块中可容纳的 slot 数 |
| S(t) | slot_mapping[t]，token t 在 cache 中的全局 slot 编号 |

**输入张量**

- Key / Value：形状 [T, H, D]，按 token 连续存储

**输出张量（KV Cache）**

- Key Cache / Value Cache：形状 [num_blocks, B, H, D]，按 block 分页存储

**Non-Head-Major 布局映射公式**

对于每个 token t（0 ≤ t < T），其 slot 编号 s = S(t)，目标物理位置为：

```
block_idx(s)    = s ÷ B          (整数除法)
block_offset(s) = s mod B

KV_Cache[ block_idx(s), block_offset(s), h, d ] = Key/Value[ t, h, d ]
    其中 0 ≤ h < H,  0 ≤ d < D
```

在底层线性寻址中，目标偏移量为：

```
tgt_offset(s) = block_idx(s) × (B × H × D) + block_offset(s) × (H × D)
```

由于 `block_stride = B × H × D`，`page_stride = H × D`，利用恒等式：

```
(s ÷ B) × B + (s mod B) = s
```

可推导出简化公式：

```
tgt_offset(s) = s × page_stride
```

**Head-Major 布局映射公式（Key 5D 布局）**

```
block_idx(s)    = s ÷ B
block_offset(s) = s mod B

Key_Cache[ block_idx(s), h, d÷x, block_offset(s), d mod x ] = Key[ t, h, d ]
Value_Cache[ block_idx(s), h, d, block_offset(s) ]           = Value[ t, h, d ]
    其中 x 为 head_size 对齐因子
```

**FP8 量化缩放**

当启用 FP8 KV Cache 时，写入前进行缩放：

```
Key_fp8[ ... ]   = Key[ t, h, d ] / k_scale
Value_fp8[ ... ] = Value[ t, h, d ] / v_scale
```

### 算子计算流程

```
┌─────────────────────────────────────────────────┐
│              Kernel Launch (grid)                │
│  grid = (num_cores,)     每个 core 负责多个 token  │
└────────────────────┬────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────┐
│  core_id = program_id(0)                        │
│  for token_idx in range(core_id, T, num_cores): │
└────────────────────┬────────────────────────────┘
                     │
          ┌──────────▼──────────┐
          │ ① 计算源地址 src_off │
          │   = token_idx ×     │
          │     key_stride      │
          └──────────┬──────────┘
                     │
          ┌──────────▼──────────┐
          │ ② 标量加载 slot_idx  │
          │   = slot_mapping    │
          │       [token_idx]   │
          └──────────┬──────────┘
                     │
              ┌──────▼──────┐
              │ slot_idx<0? │
              └──┬──────┬───┘
            Yes  │      │  No
                 │      ▼
                 │  ┌───────────────────────┐
                 │  │ ③ 计算目标地址 tgt_off │
                 │  │   = slot_idx ×        │
                 │  │     page_stride        │
                 │  └───────────┬───────────┘
                 │              │
                 │  ┌───────────▼───────────┐
                 │  │ ④ DMA 加载 Key & Value │
                 │  │   key = load(key_ptr   │
                 │  │         + src_off)      │
                 │  │   val = load(val_ptr   │
                 │  │         + src_off)      │
                 │  └───────────┬───────────┘
                 │              │
                 │       ┌──────▼──────┐
                 │       │ FP8_CACHE?  │
                 │       └──┬──────┬───┘
                 │     Yes  │      │  No
                 │          ▼      │
                 │   ┌────────────┐│
                 │   │⑤ key/=scale││
                 │   │  val/=scale││
                 │   └──────┬─────┘│
                 │          └──┬───┘
                 │             │
                 │  ┌──────────▼───────────┐
                 │  │ ⑥ DMA 写入 KV Cache   │
                 │  │   store(kv_cache_ptr  │
                 │  │     + tgt_off, key)   │
                 │  │   store(kv_cache_ptr  │
                 │  │     + tgt_off, val)   │
                 │  └───────────┬───────────┘
                 │              │
                 └──────┬───────┘
                        │
                        ▼
               (下一个 token_idx)
```

### 算子原型

| 参数 | 方向 | 类型 | 形状 / 取值 | 说明 |
|------|------|------|------------|------|
| key_ptr | 输入 | Tensor (pointer) | [num_tokens, num_heads, head_size] | 输入 Key |
| value_ptr | 输入 | Tensor (pointer) | [num_tokens, num_heads, head_size] | 输入 Value |
| slot_mapping_ptr | 输入 | Tensor (pointer) | [num_tokens] (int32) | token→slot 映射表 |
| k_scale | 输入 | Tensor (pointer) | scalar float32 | FP8 Key 缩放因子 |
| v_scale | 输入 | Tensor (pointer) | scalar float32 | FP8 Value 缩放因子 |
| key_stride | 输入 | tl.constexpr | num_heads × head_size | Key 在 token 维度的步长 |
| value_stride | 输入 | tl.constexpr | num_heads × head_size | Value 在 token 维度的步长 |
| block_stride | 输入 | tl.constexpr | block_size × num_heads × head_size | Cache 在 block 维度的步长 |
| head_stride | 输入 | tl.int32 | — | Cache 在 head 维度的步长（仅 Head-Major） |
| dim_stride_k | 输入 | tl.int32 | — | Key Cache 在 dim 分组维度的步长（仅 Head-Major） |
| dim_stride_v | 输入 | tl.int32 | — | Value Cache 在 dim 维度的步长（仅 Head-Major） |
| page_stride | 输入 | tl.constexpr | num_heads × head_size | Cache 在 slot(page) 维度的步长 |
| num_heads | 输入 | tl.constexpr | 例：16 | 注意力头数 |
| head_size | 输入 | tl.constexpr | 例：128 | 每头维度 |
| block_size | 输入 | tl.constexpr | 例：16（2 的幂） | 每个 cache block 的 slot 数 |
| x | 输入 | tl.constexpr | head_size 对齐因子 | Key 5D 布局中的分组粒度 |
| USE_HEAD_MAJOR_LAYOUT | 输入 | tl.constexpr | True / False | 是否使用 Head-Major 缓存布局 |
| FP8_KV_CACHE | 输入 | tl.constexpr | True / False | 是否启用 FP8 量化写入 |
| TILE_SIZE | 输入 | tl.constexpr | 例：2048 | 每次处理的元素数 |
| num_tokens | 输入 | tl.constexpr | 例：128 | 当前 batch 的 token 总数 |
| key_cache_ptr | 输出 | Tensor (pointer) | [num_blocks, block_size, num_heads, head_size] | Key Cache，原地写入 |
| value_cache_ptr | 输出 | Tensor (pointer) | [num_blocks, block_size, num_heads, head_size] | Value Cache，原地写入 |

### 相关约束

- 适配硬件：Atlas A2/A3 训练系列产品
- CANN 版本：8.5.0
- 数据类型：float32, float16, bfloat16
- block_size 必须为 2 的幂次

## 需求详细设计

### 需求总体设计

在保持与 GPU 版本功能完全对齐的前提下，针对昇腾 NPU 架构特点进行性能优化，达到 2.646us 的性能目标。

### 算子设计

算子核心逻辑为：每个 program 负责若干 token，对每个 token 从 Key/Value 输入中读取连续数据，根据 slot_mapping 计算目标地址后写入 KV Cache。Non-Head-Major 布局下读写均为连续内存块；Head-Major 布局下写入涉及非连续寻址。FP8 模式下写入前需做缩放。

### 算子约束限制

- UB 容量约束：单次循环 UB 占用 = 2 × TILE_SIZE × sizeof(element)，需小于 85KB
- block_size 必须为 2 的幂次
- Non-Head-Major 布局要求 block_stride = block_size × page_stride

## 可维可测分析

### 精度标准

- 与 GPU 版本 Triton 算子输出结果完全一致
- 使用 `torch.testing.assert_close` 进行精度验证
- float32: rtol=1e-05, atol=1e-05
- float16: rtol=1e-03, atol=1e-03

### 性能标准

| 指标 | 目标 |
|------|------|
| Duration (us) | ≤ 2.646 |
