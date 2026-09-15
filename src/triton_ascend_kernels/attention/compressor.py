# Copyright © 2026 Huawei Technologies Co., Ltd.
"""Compressor 算子 triton 实现。

三个 kernel 顺序执行：
  K1 投影 GEMM：x @ wkv^T / x @ wgate^T，bf16 权重，fp32 输出；
  K2 组池化：每 cmp_ratio 个 token 一组，softmax(score) 加权求和 + RMSNorm；
  K3 state_cache 更新：投影结果写回 cache，须在 K2 之后（段尾写入与段首
     残余读取会命中同一 slot）。

state_cache 为循环 buffer：cache[b, pos % cache_size] 按列存
[kv 投影 | score 投影] fp32，state_block_table[b] 提供 cache 行的间接寻址。
"""

import numpy as np
import torch
import triton
import triton.language as tl

from triton_ascend_kernels.utils import get_npu_aicore_num

MAX_CHUNK_ROWS = 8  # 大 ratio 池化路径的组内分块行数
POOL_ROWS_TILE = 16  # 池化任务合并的行数粒度
SMALL_M = 64  # 总 token 数不超过该值时投影走固定分档


def _small_m_cfg(m):
    """M <= SMALL_M 的固定 tiling 配置。"""
    bm = 16 if m <= 16 else (32 if m <= 32 else 64)
    return dict(BM=bm, BN=64, BK=1024, GROUP=8)


# ============================================================================
# K1: 投影 GEMM
# ============================================================================


@triton.jit
def _proj2_kernel(
    out0_ptr,
    out1_ptr,
    x_ptr,
    w0_ptr,
    w1_ptr,
    M,
    IN_DIM: tl.constexpr,
    OUT_DIM: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP: tl.constexpr,
):
    """双投影单 launch：x (M, IN_DIM) 分别 @ w0^T / w1^T，各写 (M, OUT_DIM)
    fp32。tile 空间 [0, 2T)（T 为单矩阵 tile 数）grid-stride 摊满全部核，
    c < T 走 w0、c >= T 走 w1。两矩阵的选择须用 if 分支、各持编译期固定
    指针（后端限制：运行时指针 select 会生成坏地址）。"""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    n_tile_count = OUT_DIM // BN
    m_tile_count = tl.cdiv(M, BM)
    total_tiles = m_tile_count * n_tile_count
    tiles_per_group = GROUP * n_tile_count
    for c in range(pid, 2 * total_tiles, num_progs):
        if c < total_tiles:
            tile_id = c
        else:
            tile_id = c - total_tiles
        swizzle_group = tile_id // tiles_per_group
        group_m_start = swizzle_group * GROUP
        group_m_tiles = (
            m_tile_count - group_m_start
            if (m_tile_count - group_m_start) < GROUP
            else GROUP
        )
        rank_in_group = tile_id - swizzle_group * tiles_per_group
        m_tile = group_m_start + rank_in_group % group_m_tiles
        n_tile = rank_in_group // group_m_tiles
        rows = m_tile * BM + offs_m
        cols = n_tile * BN + offs_n
        row_valid = rows < M
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        if c < total_tiles:
            for k0 in range(0, IN_DIM, BK):
                offs_k = k0 + tl.arange(0, BK)
                x = tl.load(
                    x_ptr + rows[:, None] * IN_DIM + offs_k[None, :],
                    mask=row_valid[:, None],
                    other=0.0,
                )
                w = tl.load(w0_ptr + offs_k[:, None] + cols[None, :] * IN_DIM)
                acc = tl.dot(x, w, acc)
            tl.store(
                out0_ptr + rows[:, None] * OUT_DIM + cols[None, :],
                acc,
                mask=row_valid[:, None],
            )
        else:
            for k0 in range(0, IN_DIM, BK):
                offs_k = k0 + tl.arange(0, BK)
                x = tl.load(
                    x_ptr + rows[:, None] * IN_DIM + offs_k[None, :],
                    mask=row_valid[:, None],
                    other=0.0,
                )
                w = tl.load(w1_ptr + offs_k[:, None] + cols[None, :] * IN_DIM)
                acc = tl.dot(x, w, acc)
            tl.store(
                out1_ptr + rows[:, None] * OUT_DIM + cols[None, :],
                acc,
                mask=row_valid[:, None],
            )


# autotune 候选，按 M 分档。
_proj_tune_configs = [
    triton.Config({"BM": 128, "BN": 256, "BK": 256, "GROUP": 8}),
    triton.Config({"BM": 128, "BN": 256, "BK": 128, "GROUP": 8}),
    triton.Config({"BM": 64, "BN": 256, "BK": 256, "GROUP": 8}),
    triton.Config({"BM": 64, "BN": 256, "BK": 128, "GROUP": 8}),
    triton.Config({"BM": 128, "BN": 128, "BK": 256, "GROUP": 8}),
    triton.Config({"BM": 64, "BN": 128, "BK": 256, "GROUP": 8}),
    triton.Config({"BM": 256, "BN": 128, "BK": 256, "GROUP": 8}),
    triton.Config({"BM": 64, "BN": 256, "BK": 256, "GROUP": 4}),
]


@triton.autotune(configs=_proj_tune_configs, key=["M"])
@triton.jit
def _proj_kernel(
    out_ptr,
    x_ptr,
    w_ptr,
    M,
    IN_DIM: tl.constexpr,
    OUT_DIM: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP: tl.constexpr,
):
    """x (M, IN_DIM) @ w^T，w 为 (OUT_DIM, IN_DIM) 行主序，输出 fp32。
    tile 行基址用 int64 计算，避免大 M 时行号 × IN_DIM 溢出 int32。"""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    n_tile_count = OUT_DIM // BN
    m_tile_count = tl.cdiv(M, BM)
    total_tiles = m_tile_count * n_tile_count
    tiles_per_group = GROUP * n_tile_count
    for tile_id in range(pid, total_tiles, num_progs):
        swizzle_group = tile_id // tiles_per_group
        group_m_start = swizzle_group * GROUP
        group_m_tiles = (
            m_tile_count - group_m_start
            if (m_tile_count - group_m_start) < GROUP
            else GROUP
        )
        rank_in_group = tile_id - swizzle_group * tiles_per_group
        m_tile = group_m_start + rank_in_group % group_m_tiles
        n_tile = rank_in_group // group_m_tiles
        rows = m_tile * BM + offs_m
        cols = n_tile * BN + offs_n
        row_valid = rows < M
        x_tile = x_ptr + (m_tile * BM).to(tl.int64) * IN_DIM
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, IN_DIM, BK):
            offs_k = k0 + tl.arange(0, BK)
            x = tl.load(
                x_tile + offs_m[:, None] * IN_DIM + offs_k[None, :],
                mask=row_valid[:, None],
                other=0.0,
            )
            w = tl.load(w_ptr + offs_k[:, None] + cols[None, :] * IN_DIM)
            acc = tl.dot(x, w, acc)
        tl.store(
            out_ptr + rows[:, None] * OUT_DIM + cols[None, :],
            acc,
            mask=row_valid[:, None],
        )


# ============================================================================
# K2: 组池化
# ============================================================================


@triton.jit
def _pooled_blocked(
    group_idx,
    start_pos,
    seg_row_base,
    cache_row,
    kv_ptr,
    score_ptr,
    cache_ptr,
    offs_h,
    CACHE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    RATIO: tl.constexpr,
    RATIO_PAD: tl.constexpr,
    CHUNK_ROWS: tl.constexpr,
    HAS_RES,
):
    """单组分块三遍循环（max / 归一系数 / 加权和）。HAS_RES=0 时不访问
    cache；组内 token 偏移 >= 0 读投影矩阵，< 0 为段前残余，读 state_cache
    (cache_row, token_pos % CACHE_SIZE)。"""
    score_max = tl.full((HEAD_DIM,), -float("inf"), dtype=tl.float32)
    for chunk0 in range(0, RATIO_PAD, CHUNK_ROWS):
        rows = chunk0 + tl.arange(0, CHUNK_ROWS)
        row_valid = rows < RATIO
        token_pos = group_idx * RATIO + rows
        seg_off = token_pos - start_pos
        in_seg = seg_off >= 0
        score_seg = tl.load(
            score_ptr + (seg_row_base + seg_off)[:, None] * HEAD_DIM + offs_h[None, :],
            mask=(row_valid & in_seg)[:, None],
            other=0.0,
        )
        if HAS_RES:
            slot = token_pos % CACHE_SIZE
            score_cache = tl.load(
                cache_ptr
                + (cache_row * CACHE_SIZE + slot[:, None]) * 2 * HEAD_DIM
                + HEAD_DIM
                + offs_h[None, :],
                mask=(row_valid & (seg_off < 0))[:, None],
                other=0.0,
            )
            score = tl.where(in_seg[:, None], score_seg, score_cache)
        else:
            score = score_seg
        score = tl.where(row_valid[:, None], score, -float("inf"))
        score_max = tl.maximum(score_max, tl.max(score, axis=0))
    exp_sum = tl.zeros((HEAD_DIM,), dtype=tl.float32)
    for chunk0 in range(0, RATIO_PAD, CHUNK_ROWS):
        rows = chunk0 + tl.arange(0, CHUNK_ROWS)
        row_valid = rows < RATIO
        token_pos = group_idx * RATIO + rows
        seg_off = token_pos - start_pos
        in_seg = seg_off >= 0
        score_seg = tl.load(
            score_ptr + (seg_row_base + seg_off)[:, None] * HEAD_DIM + offs_h[None, :],
            mask=(row_valid & in_seg)[:, None],
            other=0.0,
        )
        if HAS_RES:
            slot = token_pos % CACHE_SIZE
            score_cache = tl.load(
                cache_ptr
                + (cache_row * CACHE_SIZE + slot[:, None]) * 2 * HEAD_DIM
                + HEAD_DIM
                + offs_h[None, :],
                mask=(row_valid & (seg_off < 0))[:, None],
                other=0.0,
            )
            score = tl.where(in_seg[:, None], score_seg, score_cache)
        else:
            score = score_seg
        score = tl.where(row_valid[:, None], score, -float("inf"))
        exp_sum += tl.sum(tl.exp(score - score_max[None, :]), axis=0)
    pooled = tl.zeros((HEAD_DIM,), dtype=tl.float32)
    for chunk0 in range(0, RATIO_PAD, CHUNK_ROWS):
        rows = chunk0 + tl.arange(0, CHUNK_ROWS)
        row_valid = rows < RATIO
        token_pos = group_idx * RATIO + rows
        seg_off = token_pos - start_pos
        in_seg = seg_off >= 0
        score_seg = tl.load(
            score_ptr + (seg_row_base + seg_off)[:, None] * HEAD_DIM + offs_h[None, :],
            mask=(row_valid & in_seg)[:, None],
            other=0.0,
        )
        if HAS_RES:
            slot = token_pos % CACHE_SIZE
            score_cache = tl.load(
                cache_ptr
                + (cache_row * CACHE_SIZE + slot[:, None]) * 2 * HEAD_DIM
                + HEAD_DIM
                + offs_h[None, :],
                mask=(row_valid & (seg_off < 0))[:, None],
                other=0.0,
            )
            score = tl.where(in_seg[:, None], score_seg, score_cache)
        else:
            score = score_seg
        score = tl.where(row_valid[:, None], score, -float("inf"))
        prob = tl.exp(score - score_max[None, :]) / exp_sum[None, :]
        kv_seg = tl.load(
            kv_ptr + (seg_row_base + seg_off)[:, None] * HEAD_DIM + offs_h[None, :],
            mask=(row_valid & in_seg)[:, None],
            other=0.0,
        )
        if HAS_RES:
            slot = token_pos % CACHE_SIZE
            kv_cache = tl.load(
                cache_ptr
                + (cache_row * CACHE_SIZE + slot[:, None]) * 2 * HEAD_DIM
                + offs_h[None, :],
                mask=(row_valid & (seg_off < 0))[:, None],
                other=0.0,
            )
            kv_vals = tl.where(in_seg[:, None], kv_seg, kv_cache)
        else:
            kv_vals = kv_seg
        pooled += tl.sum(prob * kv_vals, axis=0)
    return pooled


@triton.jit
def _norm_store_1g(pooled, norm_w, eps: tl.constexpr, HEAD_DIM: tl.constexpr):
    """单组 (HEAD_DIM,) 向量的 pooled→bf16→RMSNorm，供各路径共用。"""
    pooled_bf16 = pooled.to(tl.bfloat16).to(tl.float32)
    var = tl.sum(pooled_bf16 * pooled_bf16, axis=0) / HEAD_DIM
    return (pooled_bf16 * (1.0 / tl.sqrt(var + eps)) * norm_w).to(tl.bfloat16)


@triton.jit
def _pool_kernel(
    out_ptr,
    kv_ptr,
    score_ptr,
    cache_ptr,
    norm_w_ptr,
    meta_ptr,  # 拼包 [start_pos | used_len | out_row_offset | seg_row_base]
    block_table_ptr,
    total_tasks,
    TASKS_PER_BATCH,  # 每 batch 任务槽位上界 = 1 边界 + ceil(组槽位 / GROUPS_TILE)
    NUM_BATCH,
    CACHE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    RATIO: tl.constexpr,
    RATIO_PAD: tl.constexpr,
    CHUNK_ROWS: tl.constexpr,
    GROUPS_TILE: tl.constexpr,  # 干净任务每任务合并的组数
    eps: tl.constexpr,
    SINGLE_BLOCK: tl.constexpr,
):
    """任务合并版池化。task==0 且段首有残余时为边界任务（残余组走
    _pooled_blocked）；其余任务处理 GROUPS_TILE 个连续组。"""
    pid = tl.program_id(0)
    offs_h = tl.arange(0, HEAD_DIM)
    norm_w = tl.load(norm_w_ptr + offs_h).to(tl.float32)
    for task_id in range(pid, total_tasks, tl.num_programs(0)):
        batch = task_id // TASKS_PER_BATCH
        task = task_id - batch * TASKS_PER_BATCH
        start_pos = tl.load(meta_ptr + batch)  # [0, NUM_BATCH)
        used_len = tl.load(meta_ptr + NUM_BATCH + batch)  # [NUM_BATCH, 2*NUM_BATCH)
        first_group = start_pos // RATIO
        residual = start_pos - first_group * RATIO  # 段前残余数，仅首组时可能 >0
        groups_in_batch = (start_pos + used_len) // RATIO - first_group
        has_res = residual > 0
        out_row_base = tl.load(
            meta_ptr + 2 * NUM_BATCH + batch
        )  # [2*NUM_BATCH, 3*NUM_BATCH)
        if (task == 0) & has_res & (groups_in_batch > 0):
            # 边界任务：段首残余组（每 batch 至多 1 个），cache 拼接
            seg_row_base = tl.load(
                meta_ptr + 3 * NUM_BATCH + batch
            )  # [3*NUM_BATCH, 4*NUM_BATCH)
            cache_row = tl.load(block_table_ptr + batch)
            pooled = _pooled_blocked(
                first_group,
                start_pos,
                seg_row_base,
                cache_row,
                kv_ptr,
                score_ptr,
                cache_ptr,
                offs_h,
                CACHE_SIZE,
                HEAD_DIM,
                RATIO,
                RATIO_PAD,
                CHUNK_ROWS,
                True,
            )
            norm_out = _norm_store_1g(pooled, norm_w, eps, HEAD_DIM)
            tl.store(out_ptr + out_row_base * HEAD_DIM + offs_h, norm_out)
        else:
            # 干净 tile：组 [g_lo, g_lo+GROUPS_TILE) 全部在段内；g_lo < 0
            # （纯积累段）须显式排除，否则向量路径负偏移越界。
            base = tl.where(has_res, 1, 0)
            g_lo = base + (task - base) * GROUPS_TILE
            if (g_lo >= 0) & (g_lo < groups_in_batch):
                seg_row_base = tl.load(meta_ptr + 3 * NUM_BATCH + batch)
                if SINGLE_BLOCK:
                    g_offsets = tl.arange(0, GROUPS_TILE)
                    g_valid = (g_lo + g_offsets) < groups_in_batch
                    seg_first = (
                        first_group + g_lo + g_offsets
                    ) * RATIO - start_pos  # (GT,) 各组首行段内偏移
                    if RATIO_PAD == 2:
                        # r2 特化路径
                        tile_base = (seg_row_base + seg_first)[
                            :, None
                        ] * HEAD_DIM + offs_h[None, :]
                        s0 = tl.load(
                            score_ptr + tile_base, mask=g_valid[:, None], other=-1e30
                        )
                        s1 = tl.load(
                            score_ptr + tile_base + HEAD_DIM,
                            mask=g_valid[:, None],
                            other=-1e30,
                        )
                        score_max = tl.maximum(s0, s1)
                        e0 = tl.exp(s0 - score_max)
                        e1 = tl.exp(s1 - score_max)
                        exp_sum = e0 + e1
                        kv0 = tl.load(
                            kv_ptr + tile_base, mask=g_valid[:, None], other=0.0
                        )
                        kv1 = tl.load(
                            kv_ptr + tile_base + HEAD_DIM,
                            mask=g_valid[:, None],
                            other=0.0,
                        )
                        pooled = (e0 / exp_sum) * kv0 + (e1 / exp_sum) * kv1
                    else:
                        # 其他 ratio：三遍静态展开
                        score_max = tl.full(
                            (GROUPS_TILE, HEAD_DIM), -1e30, dtype=tl.float32
                        )
                        for jj in tl.static_range(RATIO_PAD):
                            row_ok = g_valid & (jj < RATIO)
                            seg_off = seg_first + jj
                            s_j = tl.load(
                                score_ptr
                                + (seg_row_base + seg_off)[:, None] * HEAD_DIM
                                + offs_h[None, :],
                                mask=row_ok[:, None],
                                other=-1e30,
                            )
                            score_max = tl.maximum(score_max, s_j)
                        exp_sum = tl.zeros((GROUPS_TILE, HEAD_DIM), dtype=tl.float32)
                        for jj in tl.static_range(RATIO_PAD):
                            row_ok = g_valid & (jj < RATIO)
                            seg_off = seg_first + jj
                            s_j = tl.load(
                                score_ptr
                                + (seg_row_base + seg_off)[:, None] * HEAD_DIM
                                + offs_h[None, :],
                                mask=row_ok[:, None],
                                other=-1e30,
                            )
                            exp_sum += tl.exp(s_j - score_max)
                        pooled = tl.zeros((GROUPS_TILE, HEAD_DIM), dtype=tl.float32)
                        for jj in tl.static_range(RATIO_PAD):
                            row_ok = g_valid & (jj < RATIO)
                            seg_off = seg_first + jj
                            s_j = tl.load(
                                score_ptr
                                + (seg_row_base + seg_off)[:, None] * HEAD_DIM
                                + offs_h[None, :],
                                mask=row_ok[:, None],
                                other=-1e30,
                            )
                            kv_j = tl.load(
                                kv_ptr
                                + (seg_row_base + seg_off)[:, None] * HEAD_DIM
                                + offs_h[None, :],
                                mask=row_ok[:, None],
                                other=0.0,
                            )
                            pooled += (tl.exp(s_j - score_max) / exp_sum) * kv_j
                    pooled_bf16 = pooled.to(tl.bfloat16).to(tl.float32)
                    var = tl.sum(pooled_bf16 * pooled_bf16, axis=1) / HEAD_DIM
                    norm_out = (
                        pooled_bf16
                        * (1.0 / tl.sqrt(var + eps))[:, None]
                        * norm_w[None, :]
                    )
                    out_rows = out_row_base + g_lo + g_offsets
                    tl.store(
                        out_ptr + out_rows[:, None] * HEAD_DIM + offs_h[None, :],
                        norm_out.to(tl.bfloat16),
                        mask=g_valid[:, None],
                    )
                else:
                    # 大 RATIO：每任务一组走分块版
                    cache_row = tl.load(block_table_ptr + batch)
                    pooled = _pooled_blocked(
                        first_group + g_lo,
                        start_pos,
                        seg_row_base,
                        cache_row,
                        kv_ptr,
                        score_ptr,
                        cache_ptr,
                        offs_h,
                        CACHE_SIZE,
                        HEAD_DIM,
                        RATIO,
                        RATIO_PAD,
                        CHUNK_ROWS,
                        False,
                    )
                    norm_out = _norm_store_1g(pooled, norm_w, eps, HEAD_DIM)
                    out_row = out_row_base + g_lo
                    tl.store(out_ptr + out_row * HEAD_DIM + offs_h, norm_out)


@triton.jit
def _pool_decode_kernel(
    out_ptr,
    kv_ptr,
    score_ptr,
    cache_ptr,
    norm_w_ptr,
    meta_ptr,
    block_table_ptr,
    NUM_BATCH,
    CACHE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    RATIO: tl.constexpr,
    RATIO_PAD: tl.constexpr,
    CHUNK_ROWS: tl.constexpr,
    eps: tl.constexpr,
):
    """单组段特化路径（max_used_len <= RATIO，decode 形态）：每 batch 至多
    1 个组，一核一 batch。"""
    pid = tl.program_id(0)
    offs_h = tl.arange(0, HEAD_DIM)
    norm_w = tl.load(norm_w_ptr + offs_h).to(tl.float32)
    for b in range(pid, NUM_BATCH, tl.num_programs(0)):
        start_pos = tl.load(meta_ptr + b)
        used_len = tl.load(meta_ptr + NUM_BATCH + b)
        first_group = start_pos // RATIO
        residual = start_pos - first_group * RATIO
        groups = (start_pos + used_len) // RATIO - first_group
        if groups > 0:
            out_row_base = tl.load(meta_ptr + 2 * NUM_BATCH + b)
            seg_row_base = tl.load(meta_ptr + 3 * NUM_BATCH + b)
            cache_row = tl.load(block_table_ptr + b)
            # HAS_RES 须为编译期字面量
            if residual > 0:
                pooled = _pooled_blocked(
                    first_group,
                    start_pos,
                    seg_row_base,
                    cache_row,
                    kv_ptr,
                    score_ptr,
                    cache_ptr,
                    offs_h,
                    CACHE_SIZE,
                    HEAD_DIM,
                    RATIO,
                    RATIO_PAD,
                    CHUNK_ROWS,
                    True,
                )
            else:
                pooled = _pooled_blocked(
                    first_group,
                    start_pos,
                    seg_row_base,
                    cache_row,
                    kv_ptr,
                    score_ptr,
                    cache_ptr,
                    offs_h,
                    CACHE_SIZE,
                    HEAD_DIM,
                    RATIO,
                    RATIO_PAD,
                    CHUNK_ROWS,
                    False,
                )
            norm_out = _norm_store_1g(pooled, norm_w, eps, HEAD_DIM)
            tl.store(out_ptr + out_row_base * HEAD_DIM + offs_h, norm_out)


# ============================================================================
# K3: state_cache 更新（只写每段最后 min(used_len, CACHE_SIZE) 个 token）
# ============================================================================


@triton.jit
def _cache_update_kernel(
    kv_ptr,
    score_ptr,
    cache_ptr,
    meta_ptr,
    block_table_ptr,
    total_write_slots,
    WRITE_SLOTS_PER_BATCH,  # 每 batch 写槽位上界 min(max_used_len, CACHE_SIZE)
    NUM_BATCH,
    CACHE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_h = tl.arange(0, HEAD_DIM)
    for task_id in range(pid, total_write_slots, tl.num_programs(0)):
        batch = task_id // WRITE_SLOTS_PER_BATCH
        write_idx = task_id - batch * WRITE_SLOTS_PER_BATCH
        used_len = tl.load(meta_ptr + NUM_BATCH + batch)
        tail_count = used_len if used_len < CACHE_SIZE else CACHE_SIZE
        if write_idx < tail_count:
            token_in_seg = (
                used_len - tail_count + write_idx
            )  # 最后 tail_count 个 token 中的第 write_idx 个
            proj_row = tl.load(meta_ptr + 3 * NUM_BATCH + batch) + token_in_seg
            token_pos = tl.load(meta_ptr + batch) + token_in_seg
            slot = token_pos % CACHE_SIZE
            cache_row = tl.load(block_table_ptr + batch)
            kv_vals = tl.load(kv_ptr + proj_row * HEAD_DIM + offs_h)
            score_vals = tl.load(score_ptr + proj_row * HEAD_DIM + offs_h)
            tl.store(
                cache_ptr + (cache_row * CACHE_SIZE + slot) * 2 * HEAD_DIM + offs_h,
                kv_vals,
            )
            tl.store(
                cache_ptr
                + (cache_row * CACHE_SIZE + slot) * 2 * HEAD_DIM
                + HEAD_DIM
                + offs_h,
                score_vals,
            )


# ============================================================================
# Host 侧：控制量解析、拼包上传与 launch
# ============================================================================


def _ints(v):
    """控制量解析：标量 int 整批同值；list / np.ndarray 直取；tensor 走一次
    D2H（兼容）。"""
    if v is None:
        return None
    if isinstance(v, torch.Tensor):
        return v.detach().cpu().tolist()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (int, np.integer)):
        return [int(v)]
    return list(v)


# 控制量拼包的异步上传环：pinned + non_blocking 拷贝，避免同步 H2D。
_META_UPLOAD_POOLS = {}  # (device, 拼包元素数) -> _MetaUploadRing
_META_RING_SIZE = 32  # 槽位数，须大于 host 领先 device 的最大调用数


class _MetaUploadRing:
    """每槽位含锁页中转、device 副本与上传完成事件；复用槽位前等待其事件，
    避免写入中转缓冲时上一次 DMA 尚未完成。"""

    def __init__(self, n_int, dev):
        self.pinned_staging = [
            torch.empty(n_int, dtype=torch.int32).pin_memory()
            for _ in range(_META_RING_SIZE)
        ]
        self.device_slots = [
            torch.empty(n_int, dtype=torch.int32, device=dev)
            for _ in range(_META_RING_SIZE)
        ]
        self.copy_done_events = [torch.npu.Event() for _ in range(_META_RING_SIZE)]
        self.uploads_launched = 0

    def upload(self, meta_pack):
        slot = self.uploads_launched % _META_RING_SIZE
        self.uploads_launched += 1
        if self.uploads_launched > _META_RING_SIZE:
            self.copy_done_events[slot].synchronize()
        self.pinned_staging[slot].numpy()[:] = meta_pack
        self.device_slots[slot].copy_(self.pinned_staging[slot], non_blocking=True)
        self.copy_done_events[slot].record()
        return self.device_slots[slot]


def _meta_upload(meta_np, dev):
    pool_key = (str(dev), meta_np.size)
    if pool_key not in _META_UPLOAD_POOLS:
        _META_UPLOAD_POOLS[pool_key] = _MetaUploadRing(meta_np.size, dev)
    return _META_UPLOAD_POOLS[pool_key].upload(meta_np)


_CUBE_CORE_NUM = None  # AI core 数，首次查询后缓存


def _cube_core_num():
    """设备 AI core 数（grid 并行单位）。"""
    global _CUBE_CORE_NUM
    if _CUBE_CORE_NUM is None:
        _CUBE_CORE_NUM = get_npu_aicore_num()
    return _CUBE_CORE_NUM


def _pack_meta(start_pos_list, used_lens, out_row_offsets, seg_row_base, num_batch):
    return np.concatenate(
        [
            np.asarray(start_pos_list, dtype=np.int32),
            np.asarray(used_lens, dtype=np.int32),
            np.asarray(out_row_offsets, dtype=np.int32),
            np.asarray(seg_row_base, dtype=np.int32),
            np.arange(num_batch, dtype=np.int32),
        ]
    )


def compressor(
    x,
    wkv,
    wgate,
    state_cache,
    cmp_ratio,
    norm_w,
    state_block_table=None,
    cu_seqlens=None,
    seqused=None,
    start_pos=None,
    num_cores=None,
):
    """压缩 x 并返回 cmp_kv (bf16)，同时把投影结果写回 state_cache。

    x 支持 BSND 布局，或 cu_seqlens 指定的变长 packed (T, hidden) 布局；
    seqused / start_pos 为每段有效长度 / 起始位置（标量 int 整批同值，
    推荐 list[int] / np.ndarray；tensor 兼容但有 D2H 同步）；state_cache
    与 state_block_table 为 device tensor（后者缺省为恒等映射）；
    num_cores 覆盖并行核数，缺省取设备 AI core 数。
    """
    hidden_dim = x.shape[-1]
    head_dim = wkv.shape[0]
    assert (
        hidden_dim == 5120 and head_dim == 512
    ), f"expected hidden=5120, D=512, got {hidden_dim}/{head_dim}"
    ratio = int(cmp_ratio)
    assert 2 <= ratio <= 128
    # 布局归一：cu_seqlens → packed T 布局；否则 BSND
    cu_list = _ints(cu_seqlens)
    if cu_list is not None:
        num_batch = len(cu_list) - 1
        seg_len = [cu_list[i + 1] - cu_list[i] for i in range(num_batch)]
        seg_row_base = [cu_list[i] for i in range(num_batch)]
        max_seg_len = max(seg_len)
        is_packed = True
    else:
        num_batch = x.shape[0]
        seg_len = [x.shape[1]] * num_batch
        seg_row_base = [i * x.shape[1] for i in range(num_batch)]
        max_seg_len = x.shape[1]
        is_packed = False
    total_tokens = x.shape[0] if is_packed else num_batch * max_seg_len
    used_lens = _ints(seqused) if seqused is not None else list(seg_len)
    start_pos_list = _ints(start_pos) if start_pos is not None else [0] * num_batch
    # 标量（整批同值）广播到 num_batch
    if len(used_lens) == 1 and num_batch > 1:
        used_lens = used_lens * num_batch
    if len(start_pos_list) == 1 and num_batch > 1:
        start_pos_list = start_pos_list * num_batch
    assert all(sp >= 0 for sp in start_pos_list), "start_pos must be non-negative"
    assert all(
        0 <= u <= sl for u, sl in zip(used_lens, seg_len)
    ), f"seqused must be within [0, seg_len], got {used_lens} vs {seg_len}"
    cache_size = state_cache.shape[1]

    # packed 输出按有效组紧凑排布，BSND 输出每批对齐
    group_counts = [
        (spb + used_lens[b]) // ratio - spb // ratio
        for b, spb in enumerate(start_pos_list)
    ]
    total_group_count = sum(group_counts)
    out_rows_per_batch = (max_seg_len + ratio - 1) // ratio
    if is_packed:
        out_row_offsets, running = [], 0
        for b in range(num_batch):
            out_row_offsets.append(running)
            running += group_counts[b]
        out = torch.zeros(
            min(total_tokens, total_tokens // ratio + num_batch),
            head_dim,
            dtype=torch.bfloat16,
            device=x.device,
        )
    else:
        out_row_offsets = [b * out_rows_per_batch for b in range(num_batch)]
        out = torch.zeros(
            num_batch,
            out_rows_per_batch,
            head_dim,
            dtype=torch.bfloat16,
            device=x.device,
        ).view(-1, head_dim)
    meta_dev = _meta_upload(
        _pack_meta(start_pos_list, used_lens, out_row_offsets, seg_row_base, num_batch),
        x.device,
    )
    bt_lo, bt_hi = 4 * num_batch, 5 * num_batch
    block_table_ptr = (
        state_block_table.to(torch.int32).to(x.device)
        if state_block_table is not None
        else meta_dev[bt_lo:bt_hi]
    )

    # K1 投影
    kv = torch.empty(total_tokens, head_dim, dtype=torch.float32, device=x.device)
    score = torch.empty(total_tokens, head_dim, dtype=torch.float32, device=x.device)
    x_2d = x if is_packed else x.view(total_tokens, hidden_dim)
    cores = num_cores or _cube_core_num()
    if total_tokens <= SMALL_M:
        cfg = _small_m_cfg(total_tokens)
        gemm_grid = (
            min(
                cores,
                triton.cdiv(total_tokens, cfg["BM"]) * (2 * head_dim // cfg["BN"]),
            ),
        )
        _proj2_kernel[gemm_grid](
            kv,
            score,
            x_2d,
            wkv,
            wgate,
            total_tokens,
            IN_DIM=hidden_dim,
            OUT_DIM=head_dim,
            **cfg,
        )
    else:

        def gemm_grid(META):
            return (
                min(
                    cores,
                    triton.cdiv(total_tokens, META["BM"]) * (head_dim // META["BN"]),
                ),
            )

        for out_t, w in ((kv, wkv), (score, wgate)):
            _proj_kernel[gemm_grid](
                out_t, x_2d, w, total_tokens, IN_DIM=hidden_dim, OUT_DIM=head_dim
            )

    # K2 池化，之后 K3 更新 cache（先读后写）
    max_used_len = max(used_lens)
    group_slots_per_batch = (max_used_len + ratio - 1) // ratio
    padded_ratio = max(2, triton.next_power_of_2(ratio))
    single_block = padded_ratio <= MAX_CHUNK_ROWS
    groups_tile = max(1, POOL_ROWS_TILE // padded_ratio) if single_block else 1
    tasks_per_batch = 1 + (group_slots_per_batch + groups_tile - 1) // groups_tile
    total_pool_tasks = num_batch * tasks_per_batch
    if total_group_count > 0:
        if max_used_len <= ratio:
            # 单组段特化路径
            _pool_decode_kernel[(min(cores, num_batch),)](
                out,
                kv,
                score,
                state_cache,
                norm_w,
                meta_dev,
                block_table_ptr,
                num_batch,
                CACHE_SIZE=cache_size,
                HEAD_DIM=head_dim,
                RATIO=ratio,
                RATIO_PAD=padded_ratio,
                CHUNK_ROWS=min(padded_ratio, MAX_CHUNK_ROWS),
                eps=1e-20,
            )
        elif total_pool_tasks > 0:
            pool_grid = (min(cores, total_pool_tasks),)
            _pool_kernel[pool_grid](
                out,
                kv,
                score,
                state_cache,
                norm_w,
                meta_dev,
                block_table_ptr,
                total_pool_tasks,
                tasks_per_batch,
                num_batch,
                CACHE_SIZE=cache_size,
                HEAD_DIM=head_dim,
                RATIO=ratio,
                RATIO_PAD=padded_ratio,
                CHUNK_ROWS=min(padded_ratio, MAX_CHUNK_ROWS),
                GROUPS_TILE=groups_tile,
                eps=1e-20,
                SINGLE_BLOCK=single_block,
            )
    _launch_cache_update(
        kv,
        score,
        state_cache,
        meta_dev,
        block_table_ptr,
        num_batch,
        min(max_used_len, cache_size),
        cache_size,
        head_dim,
        num_cores,
    )
    shape = (
        (out.shape[0], head_dim)
        if is_packed
        else (num_batch, out_rows_per_batch, head_dim)
    )
    return out.view(*shape)


def _launch_cache_update(
    kv,
    score,
    state_cache,
    meta_dev,
    block_table_ptr,
    num_batch,
    write_slots_per_batch,
    cache_size,
    head_dim,
    num_cores,
):
    total = num_batch * write_slots_per_batch
    if total <= 0:
        return
    _cache_update_kernel[(min(num_cores or _cube_core_num(), total),)](
        kv,
        score,
        state_cache,
        meta_dev,
        block_table_ptr,
        total,
        write_slots_per_batch,
        num_batch,
        CACHE_SIZE=cache_size,
        HEAD_DIM=head_dim,
    )
