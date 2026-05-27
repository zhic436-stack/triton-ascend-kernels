# linear_attn_decode_kernel

## 1.1 产品支持情况
| 产品              | 是否支持 |
|:----------------|:----:|
| Atlas A2 训练系列产品 |  √   |
| Atlas A3 训练系列产品 |  √   |

## 1.2 功能说明
- 算子功能：线性注意力解码态专用Triton核函数，面向LLM单步Decode推理场景，实现带头维度指数衰减的KV缓存更新与线性注意力输出计算。内核内置双分支逻辑，自动区分特征维度大小：维度不超过块尺寸时一次性全量计算；维度超块尺寸时采用分块循环分片加载、更新KV缓存并逐块聚合输出，兼容任意特征维度规格。
- 计算公式：

在每个注意力头下独立完成状态更新与输出计算：
$$ratio\_exp_h = \exp(-slope\_rate_h)$$
$$KV_{new} = K \otimes V + ratio\_exp_h \times KV_{old}$$
$$output = Q \cdot KV_{new}$$

## 1.3 参数说明
| 参数名                      | 输入/输出/属性 | 描述                                     | 数据类型                     | 数据形状                       |
|--------------------------|----------|----------------------------------------|--------------------------|----------------------------|
| q_ptr                    | 输入       | 解码态Query张量指针                   | float32,float16,bfloat16 | [B, H, D]                  |
| k_ptr                    | 输入       | 解码态Key张量指针                    | float32,float16,bfloat16 | [B, H, D]                  |
| v_ptr                    | 输入       | 解码态Value张量指针                  | float32,float16,bfloat16 | [B, H, D]                  |
| kv_cache_ptr             | 输入输出    | KV状态缓存，绑定缓存槽位索引             | float32,float16,bfloat16 | [max_slots, H, D, D]       |
| slope_rate               | 输入       | 各注意力头指数衰减系数                  | float32,float16,bfloat16 | [H]                        |
| slot_idx                 | 输入       | 序列对应缓存槽位索引，-1表示跳过当前序列    | int64,int32              | [B]                        |
| output_ptr               | 输出       | 线性注意力最终输出特征                   | float32,float16,bfloat16 | [B, H, D]                  |
| D                        | 属性       | 单头特征维度大小                       | int32                    | 标量                         |
| qkv_b_stride             | 属性       | QKV张量Batch维度步长                  | int32                    | 标量                         |
| qkv_h_stride             | 属性       | QKV张量Head维度步长                   | int32                    | 标量                         |
| cache_b_stride           | 属性       | KV缓存Slot维度步长                    | int32                    | 标量                         |
| cache_h_stride           | 属性       | KV缓存Head维度步长                   | int32                    | 标量                         |
| cache_d0_stride          | 属性       | KV缓存第一维特征步长                   | int32                    | 标量                         |
| cache_d1_stride          | 属性       | KV缓存第二维特征步长                   | int32                    | 标量                         |
| BLOCK_SIZE               | 属性       | 分块计算粒度，默认固定为64               | int32                    | 标量                         |

## 1.4 约束说明
- 维度对齐约束：Q/K/V输入张量需保持形状一致，布局为 [B, H, D]。
- 分块尺寸约束：BLOCK_SIZE 固定为64，适配昇腾访存最优分。
- 内存连续性约束：所有输入输出张量、KV缓存需保证最内层维度内存连续，适配核函数指针偏移寻址逻辑。
- 槽位索引约束：slot_idx 有效值为合法缓存槽位编号，取值-1时直接跳过当前batch序列计算。
- KV缓存布局约束：KV缓存固定四维布局 [max_slots, H, D, D]，不可随意变更维度顺序。

## 1.5 调用说明
| 调用方式     | 说明                                                                 |
|----------|--------------------------------------------------------------------|
| python调用 | 通过 launch_linear_attn_decode_kernel 接口调用 _linear_attn_decode_kernel 算子 |
## 1.6 文件说明
- _linear_attn_decode_kernel.py是算子及其调用封装函数代码；
- test_benchmark.py和test_accuracy.py是泛化测试代码；
- test__linear_attn_decode_kernel.py是任务书测试脚本；
## 1.7 贡献说明
| 贡献者      | 贡献方   | 贡献算子                     | 贡献时间     | 贡献内容                                               |
|----------|-------|--------------------------|----------|----------------------------------------------------|
| yc小分队    | 个人     | linear_attn_decode_kernel | 2026/5/12 | 昇腾适配线性注意力解码Triton核函数、分块优化、多维度兼容 |
