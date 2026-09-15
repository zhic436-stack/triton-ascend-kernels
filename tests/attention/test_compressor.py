# Copyright © 2026 Huawei Technologies Co., Ltd.
"""Compressor 算子功能测试：triton 实现 vs 纯 torch 参考实现 compressor_ref。

覆盖：等长 BSND、变长 packed + cu_seqlens、seqused 截断、start_pos 残余
拼接（cache 跨段）、block_table 乱序、大 ratio 分块、decode 多步连续调用
（cache 跨调用累积）、host list 直通入参。bf16 输出按 assert_close 全元素
判定（atol=1e-2/rtol=1e-2，与 attention 族测试一致）；state_cache 为 fp32
中间量，atol=1e-5/rtol=1e-4。
"""

import pytest
import torch
import torch_npu  # noqa: F401

from triton_ascend_kernels.attention import compressor

DEV = "npu"
H_DIM, D = 5120, 512
OUT_ATOL, OUT_RTOL = 1e-2, 1e-2
CACHE_ATOL, CACHE_RTOL = 1e-5, 1e-4


def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.npu.manual_seed(seed)
    torch.npu.manual_seed_all(seed)


def cache_close(a, b):
    """cache 为 fp32 中间量，按数值容差比较。"""
    torch.testing.assert_close(a, b, atol=CACHE_ATOL, rtol=CACHE_RTOL)
    return True, (a - b).abs().max().item()


def verdict(gold, act):
    torch.testing.assert_close(act, gold, atol=OUT_ATOL, rtol=OUT_RTOL)


def weights(seed=0):
    g = torch.Generator().manual_seed(seed)
    wkv = (torch.randn(D, H_DIM, generator=g) * 0.02).to(torch.bfloat16).to(DEV)
    wgate = (torch.randn(D, H_DIM, generator=g) * 0.02).to(torch.bfloat16).to(DEV)
    norm_w = (torch.rand(D, generator=g) * 0.5 + 0.5).to(torch.bfloat16).to(DEV)
    return wkv, wgate, norm_w


def make_inputs(lens, seed=1):
    g = torch.Generator().manual_seed(seed)
    return [
        torch.randn(length, H_DIM, generator=g).to(torch.bfloat16).to(DEV)
        for length in lens
    ]


def to_bsnd(segs):
    bn, s = len(segs), max(seg.shape[0] for seg in segs)
    x = torch.zeros(bn, s, H_DIM, dtype=torch.bfloat16, device=DEV)
    for i, seg in enumerate(segs):
        n = seg.shape[0]
        x[i, :n] = seg
    return x


def fresh_cache(bn, cache_size, seed=9):
    g = torch.Generator().manual_seed(seed)
    return (
        (torch.randn(bn, cache_size, 2 * D, generator=g) * 0.02)
        .to(torch.float32)
        .to(DEV)
    )


def _ints(v):
    """host 控制量解析：tensor 走一次 D2H；标量/序列直取。"""
    if v is None:
        return None
    if isinstance(v, torch.Tensor):
        return v.detach().cpu().tolist()
    if isinstance(v, int):
        return [v]
    return list(v)


def compressor_ref(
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
):
    """纯 torch 参考实现（cache 原地更新与 triton 实现一致）。"""
    head_dim = wkv.shape[0]
    ratio = int(cmp_ratio)
    if cu_seqlens is not None:
        cu_list = (
            cu_seqlens.cpu().tolist()
            if isinstance(cu_seqlens, torch.Tensor)
            else list(cu_seqlens)
        )
        num_batch = len(cu_list) - 1
        segs = [x[lo:hi] for lo, hi in zip(cu_list, cu_list[1:])]
    else:
        num_batch = x.shape[0]
        segs = [x[i] for i in range(num_batch)]
    used_lens = _ints(seqused) if seqused is not None else [s.shape[0] for s in segs]
    start_pos_list = _ints(start_pos) if start_pos is not None else [0] * num_batch
    # 标量广播（与 compressor() 同合约）
    if len(used_lens) == 1 and num_batch > 1:
        used_lens = used_lens * num_batch
    if len(start_pos_list) == 1 and num_batch > 1:
        start_pos_list = start_pos_list * num_batch
    block_table = (
        state_block_table.cpu().tolist()
        if state_block_table is not None
        else list(range(num_batch))
    )
    cache_size = state_cache.shape[1]
    batch_outputs, group_counts_all = [], []
    for b in range(num_batch):
        xs = segs[b][: used_lens[b]]
        kv = torch.nn.functional.linear(xs.float(), wkv.float())
        scores = torch.nn.functional.linear(xs.float(), wgate.float())
        seg_start_pos = start_pos_list[b]
        first_group = seg_start_pos // ratio
        residual = seg_start_pos - first_group * ratio
        residual_rows = [
            state_cache[block_table[b], (first_group * ratio + j) % cache_size]
            for j in range(residual)
        ]
        seg_rows = (
            torch.stack([torch.cat([k, s]) for k, s in zip(kv, scores)])
            if len(kv)
            else torch.empty(0, 2 * head_dim, dtype=torch.float32, device=x.device)
        )
        tokens = torch.cat(
            [
                (
                    torch.stack(residual_rows)
                    if residual_rows
                    else torch.empty(
                        0, 2 * head_dim, dtype=torch.float32, device=x.device
                    )
                ),
                seg_rows,
            ]
        )
        group_count = tokens.shape[0] // ratio
        out_batch = torch.empty(
            group_count, head_dim, dtype=torch.bfloat16, device=x.device
        )
        for g in range(group_count):
            lo, hi = g * ratio, (g + 1) * ratio
            group_tokens = tokens[lo:hi]
            kv_part = group_tokens[:, :head_dim]
            score_part = group_tokens[:, head_dim:]
            prob = score_part.softmax(dim=0)
            pooled = (kv_part * prob).sum(dim=0)
            pooled_bf16 = pooled.to(torch.bfloat16).float()
            var = pooled_bf16.square().mean()
            out_batch[g] = (pooled_bf16 * torch.rsqrt(var + 1e-20) * norm_w.float()).to(
                torch.bfloat16
            )
        batch_outputs.append(out_batch)
        group_counts_all.append(group_count)
        for t in range(used_lens[b]):
            pos = seg_start_pos + t
            state_cache[block_table[b], pos % cache_size, :head_dim] = kv[t]
            state_cache[block_table[b], pos % cache_size, head_dim:] = scores[t]
    if cu_seqlens is None:
        seg_len_max = x.shape[1]
        rows_per_batch = (seg_len_max + ratio - 1) // ratio
        out_full = torch.zeros(
            num_batch, rows_per_batch, head_dim, dtype=torch.bfloat16, device=x.device
        )
        for b in range(num_batch):
            n = group_counts_all[b]
            out_full[b, :n] = batch_outputs[b]
        return out_full
    out_offset = 0
    out_full = torch.zeros(
        min(x.shape[0], x.shape[0] // ratio + num_batch),
        head_dim,
        dtype=torch.bfloat16,
        device=x.device,
    )
    for b in range(num_batch):
        hi = out_offset + group_counts_all[b]
        out_full[out_offset:hi] = batch_outputs[b]
        out_offset = hi
    return out_full


def compressor_ref_vec(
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
):
    """向量化参考实现：与 compressor_ref 语义一致。

    主计算（投影 GEMM、组池化、RMSNorm）整批张量化；流组装与 cache 更新
    用连续切片，全批同几何时为批量切片、否则逐批次（避免高级索引
    gather/scatter 走 AI_CPU 慢路径）。cache 更新按 slot 的连续段写，
    终态与 golden 顺序写一致。控制量合约与 compressor_ref 相同。
    """
    device = x.device
    head_dim = wkv.shape[0]
    ratio = int(cmp_ratio)

    # 布局归一与控制量解析（同 compressor_ref）
    if cu_seqlens is not None:
        cu_list = (
            cu_seqlens.cpu().tolist()
            if isinstance(cu_seqlens, torch.Tensor)
            else list(cu_seqlens)
        )
        num_batch = len(cu_list) - 1
        seg_row_base = [cu_list[i] for i in range(num_batch)]
        seg_len_list = [cu_list[i + 1] - cu_list[i] for i in range(num_batch)]
        x2d = x
        bsnd = False
    else:
        num_batch, max_seg_len, hidden = x.shape
        seg_row_base = [i * max_seg_len for i in range(num_batch)]
        seg_len_list = [max_seg_len] * num_batch
        x2d = x.reshape(-1, hidden)
        bsnd = True
    used_lens = _ints(seqused) if seqused is not None else list(seg_len_list)
    start_list = _ints(start_pos) if start_pos is not None else [0] * num_batch
    if len(used_lens) == 1 and num_batch > 1:
        used_lens = used_lens * num_batch
    if len(start_list) == 1 and num_batch > 1:
        start_list = start_list * num_batch
    block_table = (
        state_block_table.cpu().tolist()
        if state_block_table is not None
        else list(range(num_batch))
    )
    cache_size = state_cache.shape[1]
    total_tokens = x2d.shape[0]

    # 全量投影（逐行独立；与 golden 逐批 GEMM 只差分块顺序）
    kv_all = torch.nn.functional.linear(x2d.float(), wkv.float())
    sc_all = torch.nn.functional.linear(x2d.float(), wgate.float())

    # 每批次的组数与首组位置（host 量）
    first_group = [sp // ratio for sp in start_list]
    group_counts = [
        (start_list[b] + used_lens[b]) // ratio - first_group[b]
        for b in range(num_batch)
    ]
    g_max = max(max(group_counts), 1)

    # 流组装：[cache 残余行 | 段投影行]。全批同几何（各段等长、控制量全批
    # 一致、恒等块表）时退化为批量连续切片；否则按批次连续切片拷入
    # (B, G_max*r, D) 缓冲。两条路径均为连续切片，不走高级索引。
    uniform = (
        len(set(seg_len_list)) == 1
        and len(set(used_lens)) == 1
        and len(set(start_list)) == 1
        and state_block_table is None
    )
    used0 = start0 = None
    if uniform:
        used0 = used_lens[0]
        start0 = start_list[0]
        residual0 = start0 - first_group[0] * ratio
        kv_rows = kv_all.view(num_batch, seg_len_list[0], head_dim)[:, :used0]
        sc_rows = sc_all.view(num_batch, seg_len_list[0], head_dim)[:, :used0]
        if residual0:
            s0 = first_group[0] * ratio % cache_size
            n1 = min(residual0, cache_size - s0)
            end = s0 + n1
            res = state_cache[:, s0:end]
            if n1 < residual0:
                wrap = residual0 - n1
                res = torch.cat([res, state_cache[:, :wrap]], dim=1)
            kv_rows = torch.cat([res[..., :head_dim], kv_rows], dim=1)
            sc_rows = torch.cat([res[..., head_dim:], sc_rows], dim=1)
        n = group_counts[0] * ratio  # 完整组覆盖的行数（全批一致）
        if n == g_max * ratio:
            kv_pad = kv_rows[:, :n]
            sc_pad = sc_rows[:, :n]
        else:
            kv_pad = torch.zeros(
                num_batch, g_max * ratio, head_dim, dtype=torch.float32, device=device
            )
            sc_pad = torch.zeros_like(kv_pad)
    else:
        kv_pad = torch.zeros(
            num_batch, g_max * ratio, head_dim, dtype=torch.float32, device=device
        )
        sc_pad = torch.zeros_like(kv_pad)
        for b in range(num_batch):
            used = used_lens[b]
            lo = seg_row_base[b]
            hi = lo + used
            kv_seg = kv_all[lo:hi]
            sc_seg = sc_all[lo:hi]
            residual = start_list[b] - first_group[b] * ratio
            if residual:
                # 残余行位于全局 [first_group*r, start)，slot 连续（可能回绕一次）
                s0 = first_group[b] * ratio % cache_size
                n1 = min(residual, cache_size - s0)
                end = s0 + n1
                rows = [state_cache[block_table[b], s0:end]]
                if n1 < residual:
                    wrap = residual - n1
                    rows.append(state_cache[block_table[b], :wrap])
                res = torch.cat(rows, dim=0)
                kv_seg = torch.cat([res[:, :head_dim], kv_seg], dim=0)
                sc_seg = torch.cat([res[:, head_dim:], sc_seg], dim=0)
            n = group_counts[b] * ratio  # 完整组覆盖的行数
            kv_pad[b, :n] = kv_seg[:n]
            sc_pad[b, :n] = sc_seg[:n]

    # 整批组池化 + RMSNorm（组内 softmax 与 golden 同维）
    kv_g = kv_pad.view(num_batch, g_max, ratio, head_dim)
    sc_g = sc_pad.view(num_batch, g_max, ratio, head_dim)
    prob = sc_g.softmax(dim=2)
    pooled = (kv_g * prob).sum(dim=2)
    pooled_bf16 = pooled.to(torch.bfloat16).float()
    var = pooled_bf16.square().mean(dim=-1, keepdim=True)
    normed = (pooled_bf16 * torch.rsqrt(var + 1e-20) * norm_w.float()).to(
        torch.bfloat16
    )
    valid = (
        torch.arange(g_max, device=device)[None, :]
        < torch.tensor(group_counts, device=device, dtype=torch.int64)[:, None]
    )
    normed = normed * valid[..., None]

    # cache 更新：写段尾 tail = min(used, C) 个 token，slot 连续（可能回绕）
    if uniform and used0 > 0:
        tail = min(used0, cache_size)
        t0 = used0 - tail
        src = torch.cat(
            [
                kv_all.view(num_batch, seg_len_list[0], head_dim)[:, t0:used0],
                sc_all.view(num_batch, seg_len_list[0], head_dim)[:, t0:used0],
            ],
            dim=-1,
        )
        s0 = (start0 + t0) % cache_size
        n1 = min(tail, cache_size - s0)
        end = s0 + n1
        state_cache[:, s0:end] = src[:, :n1]
        if n1 < tail:
            wrap = tail - n1
            state_cache[:, :wrap] = src[:, n1:]
    elif not uniform:
        for b in range(num_batch):
            used = used_lens[b]
            if used == 0:
                continue
            tail = min(used, cache_size)
            t0 = used - tail
            lo = seg_row_base[b] + t0
            hi = lo + tail
            src = torch.cat(
                [kv_all[lo:hi], sc_all[lo:hi]],
                dim=-1,
            )
            s0 = (start_list[b] + t0) % cache_size
            n1 = min(tail, cache_size - s0)
            end = s0 + n1
            state_cache[block_table[b], s0:end] = src[:n1]
            if n1 < tail:
                wrap = tail - n1
                state_cache[block_table[b], :wrap] = src[n1:]

    if bsnd:
        rows_out = (max_seg_len + ratio - 1) // ratio
        out = torch.zeros(
            num_batch, rows_out, head_dim, dtype=torch.bfloat16, device=device
        )
        out[:, :g_max] = normed
        return out
    total_groups = sum(group_counts)
    out = torch.zeros(
        min(total_tokens, total_tokens // ratio + num_batch),
        head_dim,
        dtype=torch.bfloat16,
        device=device,
    )
    out[:total_groups] = normed[valid]
    return out


def run_case(
    segs, r, wkv, wgate, nw, cache_size=8, btab=None, su=None, sp=None, impl=compressor
):
    """BSND 输入路径：实现与参考各持一份 cache 克隆，输出与 cache 双校验。"""
    x = to_bsnd(segs)
    bn = x.shape[0]
    cache = fresh_cache(bn, cache_size)
    cache_i, cache_r = cache, cache.clone()
    btab_t = torch.tensor(btab, dtype=torch.int32, device=DEV) if btab else None
    su_t = torch.tensor(su, dtype=torch.int32, device=DEV) if su else None
    sp_t = torch.tensor(sp, dtype=torch.int32, device=DEV) if sp else None
    out_i = impl(
        x,
        wkv,
        wgate,
        cache_i,
        r,
        nw,
        state_block_table=btab_t,
        cu_seqlens=None,
        seqused=su_t,
        start_pos=sp_t,
    )
    out_r = compressor_ref(
        x,
        wkv,
        wgate,
        cache_r,
        r,
        nw,
        state_block_table=btab_t,
        cu_seqlens=None,
        seqused=su_t,
        start_pos=sp_t,
    )
    verdict(out_r, out_i)
    cache_ok, cmax = cache_close(cache_i, cache_r)
    assert cache_ok, f"state_cache mismatch, max diff {cmax:.2e}"


def run_case_T(segs, r, wkv, wgate, nw, cache_size=8, impl=compressor):
    """变长 packed T 布局（cu_seqlens）路径。"""
    cu = [0]
    for seg in segs:
        cu.append(cu[-1] + seg.shape[0])
    x = torch.cat(segs, dim=0)
    cu_t = torch.tensor(cu, dtype=torch.int32, device=DEV)
    bn = len(segs)
    cache = fresh_cache(bn, cache_size)
    cache_i, cache_r = cache, cache.clone()
    out_i = impl(x, wkv, wgate, cache_i, r, nw, cu_seqlens=cu_t)
    out_r = compressor_ref(x, wkv, wgate, cache_r, r, nw, cu_seqlens=cu_t)
    verdict(out_r, out_i)
    cache_ok, cmax = cache_close(cache_i, cache_r)
    assert cache_ok, f"state_cache mismatch, max diff {cmax:.2e}"


def test_accuracy_equal_length_bsnd():
    set_seed()
    wkv, wgate, nw = weights(0)
    run_case(make_inputs([96, 96]), 2, wkv, wgate, nw)
    run_case(make_inputs([97, 97]), 3, wkv, wgate, nw)


def test_accuracy_packed_varlen_cu_seqlens():
    set_seed()
    wkv, wgate, nw = weights(0)
    run_case_T(make_inputs([37, 64, 5]), 2, wkv, wgate, nw)
    run_case_T(make_inputs([33, 3]), 3, wkv, wgate, nw)


def test_accuracy_seqused_truncation():
    set_seed()
    wkv, wgate, nw = weights(0)
    run_case(make_inputs([96, 96]), 2, wkv, wgate, nw, su=[71, 96])


def test_accuracy_start_pos_residual_from_cache():
    """先跑一段填充 cache，第二段以 start_pos 接续，残余组从 cache 拼接。"""
    set_seed()
    wkv, wgate, nw = weights(0)
    cache = fresh_cache(2, 8)
    x1 = to_bsnd(make_inputs([97, 97]))
    compressor(
        x1,
        wkv,
        wgate,
        cache,
        3,
        nw,
        start_pos=torch.tensor([0, 0], dtype=torch.int32, device=DEV),
    )
    x2 = to_bsnd(make_inputs([64, 64], seed=2))
    sp2 = torch.tensor([97, 96], dtype=torch.int32, device=DEV)
    c2i, c2r = cache.clone(), cache.clone()
    out_i = compressor(x2, wkv, wgate, c2i, 3, nw, start_pos=sp2)
    out_r = compressor_ref(x2, wkv, wgate, c2r, 3, nw, start_pos=sp2)
    verdict(out_r, out_i)
    cache_ok, cmax = cache_close(c2i, c2r)
    assert cache_ok, f"state_cache mismatch, max diff {cmax:.2e}"


def test_accuracy_block_table_permuted():
    set_seed()
    wkv, wgate, nw = weights(0)
    run_case(make_inputs([64, 64, 64]), 2, wkv, wgate, nw, cache_size=4, btab=[2, 0, 1])


@pytest.mark.parametrize("r", [4, 16, 17, 128])
def test_accuracy_large_ratio_blocked(r):
    set_seed()
    wkv, wgate, nw = weights(0)
    run_case(make_inputs([300]), r, wkv, wgate, nw, cache_size=130)


def test_accuracy_decode_multi_step_cache_accumulation():
    """decode 语义：同一 cache 连续多段调用，逐段与参考实现对比。"""
    set_seed()
    wkv, wgate, nw = weights(0)
    segs = make_inputs([40], seed=3)[0]
    cache_i = fresh_cache(1, 8)
    cache_r = cache_i.clone()
    for step in range(5):
        lo = step * 8
        hi = lo + 8
        xt = segs[lo:hi].view(1, -1, H_DIM)
        sp = torch.tensor([step * 8], dtype=torch.int32, device=DEV)
        out_i = compressor(xt, wkv, wgate, cache_i, 2, nw, start_pos=sp)
        out_r = compressor_ref(xt, wkv, wgate, cache_r, 2, nw, start_pos=sp)
        verdict(out_r, out_i)
        cache_ok, cmax = cache_close(cache_i, cache_r)
        assert cache_ok, f"step {step}: state_cache mismatch, max diff {cmax:.2e}"


def test_accuracy_host_list_passthrough():
    """host 控制量（list 入参，零 D2H）与 tensor 入参语义一致。"""
    set_seed()
    wkv, wgate, nw = weights(0)
    segs = make_inputs([37, 64, 5])
    cu = [0, 37, 101, 106]
    x = torch.cat(segs, dim=0)
    cache_i = fresh_cache(3, 8)
    cache_r = cache_i.clone()
    out_i = compressor(
        x,
        wkv,
        wgate,
        cache_i,
        2,
        nw,
        cu_seqlens=cu,
        start_pos=[5, 0, 3],
        seqused=[37, 64, 4],
    )
    out_r = compressor_ref(
        x,
        wkv,
        wgate,
        cache_r,
        2,
        nw,
        cu_seqlens=torch.tensor(cu, dtype=torch.int32, device=DEV),
        start_pos=torch.tensor([5, 0, 3], dtype=torch.int32, device=DEV),
        seqused=torch.tensor([37, 64, 4], dtype=torch.int32, device=DEV),
    )
    verdict(out_r, out_i)
    cache_ok, cmax = cache_close(cache_i, cache_r)
    assert cache_ok, f"state_cache mismatch, max diff {cmax:.2e}"


def test_accuracy_ref_vec_semantics():
    """向量化参考实现与朴素 golden 在完整语义矩阵上对拍。"""
    set_seed()
    wkv, wgate, nw = weights(0)

    run_case(make_inputs([96, 96]), 2, wkv, wgate, nw, impl=compressor_ref_vec)
    run_case(make_inputs([97, 97]), 3, wkv, wgate, nw, impl=compressor_ref_vec)
    run_case_T(make_inputs([37, 64, 5]), 2, wkv, wgate, nw, impl=compressor_ref_vec)
    run_case(
        make_inputs([96, 96]), 2, wkv, wgate, nw, su=[71, 96], impl=compressor_ref_vec
    )
    run_case(
        make_inputs([64, 64, 64]),
        2,
        wkv,
        wgate,
        nw,
        cache_size=4,
        btab=[2, 0, 1],
        impl=compressor_ref_vec,
    )
    for r in (4, 16, 17, 128):
        run_case(
            make_inputs([300]),
            r,
            wkv,
            wgate,
            nw,
            cache_size=130,
            impl=compressor_ref_vec,
        )

    # start_pos 残余拼接：先填 cache，第二段接续（残余组从 cache 拼）
    cache = fresh_cache(2, 8)
    x1 = to_bsnd(make_inputs([97, 97]))
    compressor(
        x1,
        wkv,
        wgate,
        cache,
        3,
        nw,
        start_pos=torch.tensor([0, 0], dtype=torch.int32, device=DEV),
    )
    x2 = to_bsnd(make_inputs([64, 64], seed=2))
    sp2 = torch.tensor([97, 96], dtype=torch.int32, device=DEV)
    c2i, c2r = cache.clone(), cache.clone()
    out_i = compressor_ref_vec(x2, wkv, wgate, c2i, 3, nw, start_pos=sp2)
    out_r = compressor_ref(x2, wkv, wgate, c2r, 3, nw, start_pos=sp2)
    verdict(out_r, out_i)
    cache_ok, cmax = cache_close(c2i, c2r)
    assert cache_ok, f"state_cache mismatch, max diff {cmax:.2e}"

    # decode 语义：同一 cache 连续多段调用，逐段与 golden 对比
    segs = make_inputs([40], seed=3)[0]
    cache_i = fresh_cache(1, 8)
    cache_r = cache_i.clone()
    for step in range(5):
        lo = step * 8
        hi = lo + 8
        xt = segs[lo:hi].view(1, -1, H_DIM)
        sp = torch.tensor([step * 8], dtype=torch.int32, device=DEV)
        out_i = compressor_ref_vec(xt, wkv, wgate, cache_i, 2, nw, start_pos=sp)
        out_r = compressor_ref(xt, wkv, wgate, cache_r, 2, nw, start_pos=sp)
        verdict(out_r, out_i)
        cache_ok, cmax = cache_close(cache_i, cache_r)
        assert cache_ok, f"step {step}: state_cache mismatch, max diff {cmax:.2e}"

    # host list 直通（标量广播 + 变长 packed + seqused/start_pos）
    segs = make_inputs([37, 64, 5])
    cu = [0, 37, 101, 106]
    x = torch.cat(segs, dim=0)
    cache_i = fresh_cache(3, 8)
    cache_r = cache_i.clone()
    out_i = compressor_ref_vec(
        x,
        wkv,
        wgate,
        cache_i,
        2,
        nw,
        cu_seqlens=cu,
        start_pos=[5, 0, 3],
        seqused=[37, 64, 4],
    )
    out_r = compressor_ref(
        x,
        wkv,
        wgate,
        cache_r,
        2,
        nw,
        cu_seqlens=torch.tensor(cu, dtype=torch.int32, device=DEV),
        start_pos=torch.tensor([5, 0, 3], dtype=torch.int32, device=DEV),
        seqused=torch.tensor([37, 64, 4], dtype=torch.int32, device=DEV),
    )
    verdict(out_r, out_i)
    cache_ok, cmax = cache_close(cache_i, cache_r)
    assert cache_ok, f"state_cache mismatch, max diff {cmax:.2e}"


def test_accuracy_decode_single_token_path():
    """decode 单 token 步进（max_used_len <= ratio，走 _pool_decode_kernel）：
    奇偶 start_pos 交替覆盖残余 / 非残余两条 HAS_RES 分支，cache 跨步累积；
    末尾另测批量单 token、同调用内混布奇偶 start_pos。
    """
    set_seed()
    wkv, wgate, nw = weights(0)
    stream = make_inputs([12], seed=3)[0]
    cache_i = fresh_cache(1, 8)
    cache_r = cache_i.clone()
    for step in range(12):
        xt = stream[step].view(1, 1, H_DIM)
        sp = torch.tensor([step], dtype=torch.int32, device=DEV)
        out_i = compressor(xt, wkv, wgate, cache_i, 2, nw, start_pos=sp)
        out_r = compressor_ref(xt, wkv, wgate, cache_r, 2, nw, start_pos=sp)
        verdict(out_r, out_i)
        cache_ok, cmax = cache_close(cache_i, cache_r)
        assert cache_ok, f"step {step}: state_cache mismatch, max diff {cmax:.2e}"

    xb = to_bsnd(make_inputs([1, 1, 1], seed=4))
    cache = fresh_cache(3, 8)
    c2i, c2r = cache, cache.clone()
    sp = torch.tensor([5, 4, 0], dtype=torch.int32, device=DEV)
    out_i = compressor(xb, wkv, wgate, c2i, 2, nw, start_pos=sp)
    out_r = compressor_ref(xb, wkv, wgate, c2r, 2, nw, start_pos=sp)
    verdict(out_r, out_i)
    cache_ok, cmax = cache_close(c2i, c2r)
    assert cache_ok, f"state_cache mismatch, max diff {cmax:.2e}"
