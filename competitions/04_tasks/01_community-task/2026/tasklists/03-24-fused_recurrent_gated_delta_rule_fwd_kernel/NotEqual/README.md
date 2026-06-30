# fused_recurrent_gated_delta_rule_fwd_kernel
## 产品支持情况
| 产品              | 是否支持 |
|:----------------|:----:|
| Atlas A2 训练系列产品 |  √   |
| Atlas A3 训练系列产品 |  √   |
## 功能说明
- 算子功能：Gated Delta Rule前向循环计算，在时间步T的维度上严格顺序迭代，利用输入的Query（q）、Key（k）、Value（v）、Gate（g）、Beta（beta）逐步更新隐藏状态h_t，并计算当前步的输出o_t。
- 计算公式：
    在每个时间步$t$的核心状态更新与输出计算过程如下：
    $$q_t = q_t \times \text{scale}$$
    $$h_t^{-} = h_{t-1} \odot \exp(g_t)$$
    $$\hat{v}_t = (v_t - h_t^{-} k_t) \odot \beta_t$$
    $$h_t = h_t^{-} + \hat{v}_t k_t^T$$
    $$o_t = h_t q_t$$
## 参数说明
| 参数名                      | 输入/输出/属性 | 描述                                     | 数据类型                     | 数据形状                       |
|--------------------------|----------|----------------------------------------|--------------------------|----------------------------|
| q                        | 输入       | Query矩阵<br>变长模式下B退化，总长为all             | float32,float16,bfloat16 | [B, T, H, K]或[all, H, K]   |
| k                        | 输入       | Key矩阵                                  | float32,float16,bfloat16 | [B, T, H, K]或[all, H, K]   |
| v                        | 输入       | Value矩阵                                | float32,float16,bfloat16 | [B, T, HV, V]或[all, HV, V] |
| g                        | 输入       | 衰减门控参数<br>形状取决于是否开启IS_KDA              | float32,float16,bfloat16 | [..., HV]或[..., HV, K]     |
| beta                     | 输入       | 缩放系数<br>形状取决于是否开启IS_BETA_HEADWISE      | float32,float16,bfloat16 | [..., HV]或[..., HV, V]     |
| o                        | 输出       | 输出特征矩阵                                 | float32,float16,bfloat16 | [B, T, HV, V]或[all, HV, V] |
| h0                       | 可选输入     | 初始隐藏状态<br>连续批处理下为Paged状态池              | float32,float16,bfloat16 | [N, HV, K, V]或Cache尺寸      |
| ht                       | 输出       | 更新后的隐藏状态<br>逐token或逐序列                 | float32,float16,bfloat16 | [all, HV, K, V]或Cache尺寸    |
| cu_seqlens               | 可选输入     | 变长模式下各序列的累加长度（起止索引）                    | int64,int32              | [N+1]                      |
| ssm_state_indices        | 可选输入     | 连续批处理模式下，状态Cache的槽位索引数组                | int64,int32              | [N]或[N, T]                 |
| num_accepted_tokens      | 可选输入     | Speculative Decoding下，每个序列实际接受的token数量 | int64,int32              | [N]                        |
| scale                    | 输入       | 对Query进行缩放的系数                          | float32,float16,bfloat16 | 标量                         |
| N                        | 属性       | 序列的数量                                  | int64                    | 标量                         |
| T                        | 属性       | 序列长度或token总长（all）                      | int64                    | 标量                         |
| B                        | 属性       | Batch Size                             | int32                    | 标量                         |
| H                        | 属性       | Query/Key对应的头数                         | int32                    | 标量                         |
| HV                       | 属性       | Value对应的头数                             | int32                    | 标量                         |
| K                        | 属性       | Query/Key对应的特征维度大小                     | int32                    | 标量                         |
| V                        | 属性       | Value对应的特征维度大小                         | int32                    | 标量                         |
| BK                       | 属性       | K维度的Block切分大小                          | int32                    | 标量                         |
| BV                       | 属性       | V维度的Block切分大小                          | int32                    | 标量                         |
| stride_init_state_token  | 属性       | h0状态在token维度的步长                        | int32                    | 标量                         |
| stride_final_state_token | 属性       | ht状态在token维度的步长                        | int32                    | 标量                         |
| stride_indices_seq       | 属性       | ssm_state_indices的batch维度步长            | int32                    | 标量                         |
| stride_indices_tok       | 属性       | ssm_state_indices的token维度步长            | int32                    | 标量                         |
| USE_INITIAL_STATE        | 属性       | 是否启用初始状态h0的加载                          | bool                     | 标量                         |
| INPLACE_FINAL_STATE      | 属性       | 是否将每个时间步的状态结果就地覆盖写入                    | bool                     | 标量                         |
| IS_BETA_HEADWISE         | 属性       | Beta参数是否在特征维度上展开为向量                    | bool                     | 标量                         |
| USE_QK_L2NORM_IN_KERNEL  | 属性       | 是否在内核中动态计算Query和Key的L2归一化              | bool                     | 标量                         |
| IS_VARLEN                | 属性       | 是否开启变长序列输入支持                           | bool                     | 标量                         |
| IS_CONTINUOUS_BATCHING   | 属性       | 是否开启连续批处理                              | bool                     | 标量                         |
| IS_SPEC_DECODING         | 属性       | 是否开启Speculative Decoding支持             | bool                     | 标量                         |
| IS_KDA                   | 属性       | Gate参数是否带有K维度特化                        | bool                     | 标量                         |
## 约束说明
- NK约束：由于时间步T的循环中，未对i_k执行跨block的Reduction操作，当前算子的数学逻辑假定K维度被完全容纳在一个Block中。因此必须满足NK == 1，即 BK >= K。
- GVA头数比例约束：由于代码中包含逻辑i_h = i_hv // (HV // H)，这意味着Value的头数HV必须能被Query/Key的头数H整除，且HV >= H。
- Block Size对齐约束：BK和BV应该设定为2的幂次方，以确保Triton编译器能够最大化显存加载效率并正确生成底层指令。
- 连续内存约束：核函数基于线性偏移量直接计算指针，这要求q、k、v、g、beta在其最内层特征维度上必须是连续的。
## 调用说明
| 调用方式     | 说明                                                                                     |
|----------|----------------------------------------------------------------------------------------|
| python调用 | 通过fused_recurrent_gated_delta_rule接口方式调用fused_recurrent_gated_delta_rule_fwd_kernel算子。 |
## 贡献说明
| 贡献者      | 贡献方   | 贡献算子                                        | 贡献时间     | 贡献内容                                               |
|----------|-------|---------------------------------------------|----------|----------------------------------------------------|
| NotEqual | 个人开发者 | fused_recurrent_gated_delta_rule_fwd_kernel | 2026/5/2 | fused_recurrent_gated_delta_rule_fwd_kernel算子适配开源仓 |
