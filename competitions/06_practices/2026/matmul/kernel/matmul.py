"""
Triton Matmul算子实现
基于设计方案的高性能矩阵乘法实现
支持FP16输入 + FP32累加
"""

import torch
import triton
import torch_npu
import triton.language as tl


# =============================================================================
# Kernel实现
# =============================================================================

@triton.autotune(
    configs=[
        # 配置1: 大矩阵高性能
        triton.Config(
            {'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 64, 'GROUP_SIZE_M': 8},
            num_stages=3, num_warps=8,
        ),
        # 配置2: 平衡配置
        triton.Config(
            {'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8},
            num_stages=4, num_warps=4,
        ),
        # 配置3: 小矩阵优化
        triton.Config(
            {'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 32, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8},
            num_stages=5, num_warps=2,
        ),
        # 配置4: 中等矩阵
        triton.Config(
            {'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8},
            num_stages=4, num_warps=4,
        ),
        # 配置5: 方形矩阵
        triton.Config(
            {'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8},
            num_stages=4, num_warps=4,
        ),
        # 配置6: 窄矩阵优化
        triton.Config(
            {'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8},
            num_stages=4, num_warps=4,
        ),
        # 配置7: 小矩阵通用
        triton.Config(
            {'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8},
            num_stages=5, num_warps=2,
        ),
    ],
    key=['M', 'N', 'K'],
)

@triton.jit
def matmul_kernel(
    # 数据指针
    a_ptr, b_ptr, c_ptr,
    # 矩阵维度
    M, N, K,
    # A矩阵步长
    stride_am, stride_ak,
    # B矩阵步长
    stride_bk, stride_bn,
    # C矩阵步长
    stride_cm, stride_cn,
    # Block大小 (编译时常量)
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    # L2优化分组大小
    GROUP_SIZE_M: tl.constexpr,
):
    # -------------------------------------------------------------------------
    # 1. 计算程序ID (Grouped Ordering)
    # -------------------------------------------------------------------------
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    
    # 计算当前Block所属的group
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    
    # 计算当前Block在M和N维度的索引
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m
    
    # -------------------------------------------------------------------------
    # 2. 初始化指针
    # -------------------------------------------------------------------------
    # 计算当前Block的偏移量
    # 使用% M/% N边界保护，防止BLOCK_SIZE>矩阵大小时越界访问
    offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    
    # 计算A和B的指针 (使用广播实现二维索引)
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)
    
    # -------------------------------------------------------------------------
    # 3. 初始化累加器 (FP32)
    # -------------------------------------------------------------------------
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    
    # -------------------------------------------------------------------------
    # 4. K维度分块循环
    # -------------------------------------------------------------------------
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        # 计算当前K块的边界掩码
        k_mask = offs_k[None, :] < K - k * BLOCK_SIZE_K
        
        # 加载A和B的当前K块 (带边界检查)
        a = tl.load(a_ptrs, mask=k_mask, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0)
        
        # 矩阵乘法累加 (调用Tensor Core)
        accumulator += tl.dot(a, b)
        
        # 前进到下一个K块
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk
    
    # -------------------------------------------------------------------------
    # 5. 结果存储 (FP32 -> FP16)
    # -------------------------------------------------------------------------
    c = accumulator.to(tl.float16)
    
    # 计算C矩阵的指针
    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    
    # 边界掩码 (M和N维度)
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    
    # 存储结果
    tl.store(c_ptrs, c, mask=c_mask)

# =============================================================================
# Python封装接口
# =============================================================================

def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # 输入校验
    assert a.shape[1] == b.shape[0], f"维度不匹配: A={a.shape}, B={b.shape}"
    # assert a.is_cuda and b.is_cuda, "输入必须是CUDA张量"
    assert a.dtype in [torch.float16, torch.bfloat16, torch.float32], "不支持的输入类型"
    
    # 获取维度
    M, K = a.shape
    K, N = b.shape
    
    # 创建输出张量
    c = torch.empty((M, N), device=a.device, dtype=torch.float16)
    
    # 计算Grid大小
    grid = lambda META: (
        triton.cdiv(M, META['BLOCK_SIZE_M']) * triton.cdiv(N, META['BLOCK_SIZE_N']),
    )
    
    # 启动Kernel
    matmul_kernel[grid](
        a, b, c,
        M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1)
    )
    
    return c
