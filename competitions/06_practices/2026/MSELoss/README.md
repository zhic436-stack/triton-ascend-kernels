# MSELoss

## 算子原型

### 原型设计

| 名称 | 类别 | dtype | shape | 介绍 |
|------|------|-------|-------|------|
| x | 输入 | fp16/fp32 | 任意形状 | 输入张量 1 |
| y | 输入 | fp16/fp32 | 同 x | 输入张量 2 |
| reduction | 参数 | - | - | 归约模式：'none', 'mean', 'sum' |
| output | 输出 | fp16/fp32 | 取决于 reduction | MSE 损失值 |

**输出形状**：
- reduction='none': 与输入相同
- reduction='mean'/'sum': 标量

### 相关约束

- x 和 y 必须具有相同的形状和数据类型
- reduction 参数必须是 'none', 'mean', 'sum' 之一
- 输入张量必须在同一设备上（NPU 或 GPU）

## 算子流程

```
输入 x, y
    ↓
动态选择 BLOCK_SIZE
    ↓
分块计算 (x - y)²
    ↓
根据 reduction 模式处理
    ├─ none: 直接返回逐元素结果
    ├─ sum: atomic_add 累加
    └─ mean: atomic_add 累加后除以元素个数
    ↓
输出结果
```
