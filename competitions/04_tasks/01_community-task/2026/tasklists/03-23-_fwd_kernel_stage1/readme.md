# Decode Attention Stage1

## 功能说明
昇腾 NPU 版 vLLM Decode Attention Stage1 算子，实现分页 KV Cache 的 decode attention 计算。

## 支持的数据类型
- float16

## 输入输出
- Q: [batch, head_num, Lk]
- K_Buffer/V_Buffer: 分页 KV Cache
- Att_Out: [batch, head_num, NUM_KV_SPLITS, Lv+1]

## 使用示例
见 tests/test__fwd_kernel_stage1.py

## 性能数据
- 当前 pt 文件 shape (batch=2, head=8, seq=128): 片上时间 12.0us
