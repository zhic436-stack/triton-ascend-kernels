# 需求分析
## fused_recurrent_gated_delta_rule_fwd_kernel算子现状分析
通过对GPU版fused_recurrent_gated_delta_rule_fwd_kernel算子的分析，当前支持的能力如下：
- 基础时序循环计算：实现了Gated Delta Rule的前向循环计算。在时间步T的维度上，通过严格的顺序迭代，利用输入的Query（q）、Key（k）、Value（v）、Gate（g）、Beta（beta）逐步更新隐藏状态h_t，并计算当前步的输出o_t。
- 支持GVA：支持Query/Key的头数（H）与Value/Gate的头数（HV）不一致。通过计算比例HV // H，使得多个Value头可以共享同一个Query/Key头的数据。
- 支持变长序列输入（IS_VARLEN）：通过cu_seqlens数组标识每个序列的起止位置，支持将batch内不同长度的序列展平拼接为一维连续内存进行计算，从而彻底消除padding带来的计算和显存冗余。
- 支持连续批处理机制（IS_CONTINUOUS_BATCHING）：在推理场景下，通过ssm_state_indices数组动态映射和寻址隐藏状态h_t在Paged Memory中的槽位，无需保证状态张量在内存中的连续性。
- 支持Speculative Decoding（IS_SPEC_DECODING）：引入num_accepted_tokens参数，使得初始状态的读取可以精准定位到已接受token所对应的隐藏状态位置。
- 灵活的张量广播与维度特化：
  - IS_BETA_HEADWISE：支持beta作为单个头的标量（[..., HV]）或扩展为特征维度大小的向量（[..., HV, V]）。
  - IS_KDA：支持g作为一个常规标量（[..., HV]），或依赖于K维度的向量（[..., HV, K]）。
- 支持QK L2归一化（USE_QK_L2NORM_IN_KERNEL）：支持在内核计算核心循环中，实时对Query和Key切块进行L2归一化，提升数值稳定性。
- 灵活的状态持久化（INPLACE_FINAL_STATE）：支持将每个时间步或最终步的隐藏状态原地覆盖写入，或写入到独立分配的ht显存中，以此节省显存开销。

GPU版fused_recurrent_gated_delta_rule_fwd_kernel算子的整体流程图如下图所示：
```mermaid
graph TD
    A(input) --> B[读取3D grid中编号];
    B --> C[计算各维度切块编号i_k, i_v, i_n, i_hv, i_h];
    C --> D{if IS_VARLEN:};
    D -- 满足 --> E[从cu_seqlens中读取bos, eos];
    E --> F[all = T]; ;
    F --> G[T = eos - bos] --> J;
    D -- 不满足 --> H[bos, eos = i_n * T, i_n * T + T];
    H --> I[all = B * T];
    I --> J{if T == 0:} -- 满足 --> BL;
    J -- 不满足 --> K[计算各维度切块偏移范围o_k, o_v];
    K --> L[计算各切块指针p_q, p_k, p_v];
    L --> M{if IS_BETA_HEADWISE:};
    M -- 满足 --> N[计算向量beta切块指针p_beta] --> P;
    M -- 不满足 --> O[计算标量beta切块指针p_beta];
    O --> P{if not IS_KDA:};
    P -- 满足 --> Q[计算标量g切块指针p_g] --> S;
    P -- 不满足 --> R[计算KDA模式g切块指针p_gk];
    R --> S[计算输出切块指针p_o];
    S --> T[计算各维度掩码mask_k, mask_v, mask_h];
    T --> U[分配全0隐藏状态b_h];
    U --> V{if USE_INITIAL_STATE:};
    V -- 满足 --> W{if IS_CONTINUOUS_BATCHING:};
    W -- 满足 --> X{if IS_SPEC_DECODING:};
    X -- 满足 --> Y[由num_accepted_tokens决定初始状态位置i_t] --> AA;
    X -- 不满足 --> Z[i_t = 0];
    Z --> AA[根据i_t读取state_idx];
    AA --> AB{if state_idx < 0:} -- 满足 --> BL;
    AB -- 不满足 --> AC[根据state_idx定位h0起始地址p_h0] --> AE;
    W -- 不满足 --> AD[根据bos定位h0起始地址p_h0];
    AD --> AE[计算h0 2D切块指针p_h0];
    AE --> AF[读取h0切块加到b_h] --> AG;
    V -- 不满足 --> AG{"for i_t in range(0, T):"};
    AG -- 满足 --> AH[读取切块b_q, b_k, b_v];
    AH --> AI{if USE_QK_L2NORM_IN_KERNEL:};
    AI -- 满足 --> AJ["b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)"];
    AJ --> AK["b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)"] --> AL;
    AI -- 不满足 --> AL[b_q = b_q * scale];
    AL --> AM{if not IS_KDA:};
    AM -- 满足 --> AN[读取切块b_g];
    AN --> AO["b_h *= exp(b_g)"] --> AR;
    AM -- 不满足 --> AP[读取切块b_gk];
    AP --> AQ["b_h *= exp(b_gk[None, :])"];
    AQ --> AR["b_v -= tl.sum(b_h * b_k[None, :], 1)"];
    AR --> AS{if IS_BETA_HEADWISE:};
    AS -- 满足 --> AT[读取向量b_beta切块] --> AV;
    AS -- 不满足 --> AU[读取标量b_beta切块];
    AU --> AV[b_v *= b_beta];
    AV --> AW["b_h += b_v[:, None] * b_k[None, :]"];
    AW --> AX["b_o = tl.sum(b_h * b_q[None, :], 1)"];
    AX --> AY[写入切块b_o];
    AY --> AZ{if INPLACE_FINAL_STATE:};
    AZ -- 满足 --> BA[读取final_state_idx];
    BA --> BB{if final_state_idx >= 0:};
    BB -- 满足 --> BC[根据final_state_idx定位ht起始地址p_ht] --> BE;
    BB -- 不满足 --> BG;
    AZ -- 不满足 --> BD[根据bos + i_t定位ht起始地址p_ht];
    BD --> BE[计算ht 2D切块指针p_ht];
    BE --> BF[写入切块b_h到p_ht];
    BF --> BG[计算下一时间步各切块指针p_q, p_k, p_o, p_v];
    BG --> BH{if not IS_KDA:};
    BH -- 满足 --> BI[计算下一时间步标量g切块指针p_g] --> BK;
    BH -- 不满足 --> BJ[计算下一时间步KDA模式g切块指针p_gk];
    BJ --> BK[计算下一时间步beta切块指针p_beta] --> AG;
    AG -- 不满足 --> BL(return);
```
## 算子原型
1. 原型设计

   | 名称                       | 类别   | dtype                    | shape                      | 介绍                                     |
   |--------------------------|------|--------------------------|----------------------------|----------------------------------------|
   | q                        | 输入   | float16/bfloat16/float32 | [B, T, H, K]或[all, H, K]   | Query矩阵<br>变长模式下B退化，总长为all             |
   | k                        | 输入   | float16/bfloat16/float32 | [B, T, H, K]或[all, H, K]   | Key矩阵                                  |
   | v                        | 输入   | float16/bfloat16/float32 | [B, T, HV, V]或[all, HV, V] | Value矩阵                                |
   | g                        | 输入   | float16/bfloat16/float32 | [..., HV]或[..., HV, K]     | 衰减门控参数<br>形状取决于是否开启IS_KDA              |
   | beta                     | 输入   | float16/bfloat16/float32 | [..., HV]或[..., HV, V]     | 缩放系数<br>形状取决于是否开启IS_BETA_HEADWISE      |
   | o                        | 输出   | float16/bfloat16/float32 | [B, T, HV, V]或[all, HV, V] | 输出特征矩阵                                 |
   | h0                       | 可选输入 | float16/bfloat16/float32 | [N, HV, V, K]或Cache尺寸      | 初始隐藏状态<br>连续批处理下为Paged状态池              |
   | ht                       | 输出   | float16/bfloat16/float32 | [all, HV, V, K]或Cache尺寸    | 更新后的隐藏状态<br>逐token或逐序列                 |
   | cu_seqlens               | 可选输入 | int32/int64              | [N+1]                      | 变长模式下各序列的累加长度（起止索引）                    |
   | ssm_state_indices        | 可选输入 | int32/int64              | [N]或[N, T]                 | 连续批处理模式下，状态Cache的槽位索引数组                |
   | num_accepted_tokens      | 可选输入 | int32/int64              | [N]                        | Speculative Decoding下，每个序列实际接受的token数量 |
   | scale                    | 输入   | float16/bfloat16/float32 | 标量                         | 对Query进行缩放的系数                          |
   | N                        | tl变量 | int64                    | 标量                         | 序列的数量                                  |
   | T                        | tl变量 | int64                    | 标量                         | 序列长度或token总长（all）                      |
   | B                        | tl常量 | int32                    | 标量                         | Batch Size                             |
   | H                        | tl常量 | int32                    | 标量                         | Query/Key对应的头数                         |
   | HV                       | tl常量 | int32                    | 标量                         | Value对应的头数                             |
   | K                        | tl常量 | int32                    | 标量                         | Query/Key对应的特征维度大小                     |
   | V                        | tl常量 | int32                    | 标量                         | Value对应的特征维度大小                         |
   | BK                       | tl常量 | int32                    | 标量                         | K维度的Block切分大小                          |
   | BV                       | tl常量 | int32                    | 标量                         | V维度的Block切分大小                          |
   | stride_init_state_token  | tl常量 | int32                    | 标量                         | h0状态在token维度的步长                        |
   | stride_final_state_token | tl常量 | int32                    | 标量                         | ht状态在token维度的步长                        |
   | stride_indices_seq       | tl常量 | int32                    | 标量                         | ssm_state_indices的batch维度步长            |
   | stride_indices_tok       | tl常量 | int32                    | 标量                         | ssm_state_indices的token维度步长            |
   | USE_INITIAL_STATE        | tl常量 | bool                     | 标量                         | 是否启用初始状态h0的加载                          |
   | INPLACE_FINAL_STATE      | tl常量 | bool                     | 标量                         | 是否将每个时间步的状态结果就地覆盖写入                    |
   | IS_BETA_HEADWISE         | tl常量 | bool                     | 标量                         | Beta参数是否在特征维度上展开为向量                    |
   | USE_QK_L2NORM_IN_KERNEL  | tl常量 | bool                     | 标量                         | 是否在内核中动态计算Query和Key的L2归一化              |
   | IS_VARLEN                | tl常量 | bool                     | 标量                         | 是否开启变长序列输入支持                           |
   | IS_CONTINUOUS_BATCHING   | tl常量 | bool                     | 标量                         | 是否开启连续批处理                              |
   | IS_SPEC_DECODING         | tl常量 | bool                     | 标量                         | 是否开启Speculative Decoding支持             |
   | IS_KDA                   | tl常量 | bool                     | 标量                         | Gate参数是否带有K维度特化                        |
2. 相关约束
- NK约束：由于时间步T的循环中，未对i_k执行跨block的Reduction操作，当前算子的数学逻辑假定K维度被完全容纳在一个Block中。因此必须满足NK == 1，即 BK >= K。K维度大小受到Triton共享内存块大小的限制（通常不能过大，例如最大一般为128或256）。
- GVA头数比例约束：由于代码中包含逻辑i_h = i_hv // (HV // H)，这意味着Value的头数HV必须能被Query/Key的头数H整除，且HV >= H。
- Block Size对齐约束：BK和BV应该设定为2的幂次方，以确保Triton编译器能够最大化显存加载效率并正确生成底层指令。
- 连续内存约束：核函数基于线性偏移量直接计算指针，这要求q、k、v、g、beta在其最内层特征维度上必须是连续的。
# 需求详细设计
## 算子设计
- tiling策略：算子计算过程涉及数据的维度信息，host侧需要根据各输入的有无及维度提取出各参数。
- 分核策略：grid采用一维，优先将分核的数量设为硬件的物理核数；输入数据在K、V、N、H/HV维度可并行，按一定粒度均分任务。
- 核内切分策略：开启multiBuffer，tile块大小使用自动调优，利用mask处理尾块。
- 其余部分算子流程与GPU版类似。
## 优化思路与策略，以及实现方法
- GPU版支持高性能场景使用tldevice.fast_expf，NPU无此功能，需要全部替换为tl.exp；其余不涉及GPU专属API。
- 需要关注数据搬运的数据块特性，综合考虑对齐大小、连续性、UB占用量等多种因素，可借助Autotune寻找性能最优参数组合。
- 任务的并行划分方式影响L2 Cache命中率，需要关注复用情况和连续性。
- 编译选项（multibuffer等）可能对性能有影响，需要测试相关选项。
## 支持硬件
Atlas A2/A3 训练系列产品
## 算子约束限制
测试脚本仅涉及float32/无可选输入的核心场景，需要重点关注，其它场景支持程度/性能可视情况决定。
# 可维可测分析
## 精度标准/性能标准
| 验收标准 | 描述                                            |
|------|-----------------------------------------------|
| 精度标准 | 测试脚本中test_context_fwd_kernel执行通过              |
| 性能标准 | 测试脚本中test_perf执行后op_statistic.csv中算子用时≤2.44us |
