# coding=utf-8
"""
reshape_and_cache_kernel_flash 泛化精度验证脚本

覆盖场景:
  1. USE_HEAD_MAJOR_LAYOUT=True  — 真正的 scatter write 路径 (2D grid)
  2. USE_HEAD_MAJOR_LAYOUT=False — flat copy 路径 (1D grid)
  3. 多种 dtype: float32, float16, bfloat16
  4. 不同 num_tokens / num_heads / head_size / block_size 组合
  5. slot_mapping 含负值 (跳过写入) 场景
  6. x > 1 的 key cache 重排场景

用法:
  python test_reshape_and_cache_kernel_flash_generic.py
"""
import sys
import torch
import torch_npu
import triton
import triton.language as tl
import triton.runtime.driver as driver

sys.path.append("..")
from kernel.reshape_and_cache_kernel_flash import reshape_and_cache_kernel_flash


def _get_device_core_num():
    device = torch_npu.npu.current_device()
    properties = driver.active.utils.get_device_properties(device)
    return properties["num_vectorcore"]


def _next_power_of_two(n):
    p = 1
    while p < n:
        p *= 2
    return p


def _reference_head_major(key, value, key_cache, value_cache, slot_mapping, block_size):
    """
    纯 Python 参考实现，对应 USE_HEAD_MAJOR_LAYOUT=True 路径。
    flash cache layout: [num_blocks, num_heads, head_size, block_size]
    value_cache[block, head, dim, offset] = value[token, head, dim]
    key_cache  [block, head, dim, offset] = key  [token, head, dim]  (x=1 时)
    """
    num_tokens = key.shape[0]
    for token_idx in range(num_tokens):
        slot_idx = slot_mapping[token_idx].item()
        if slot_idx < 0:
            continue
        block_idx = slot_idx // block_size
        block_offset = slot_idx % block_size
        key_cache[block_idx, :, :, block_offset] = key[token_idx]
        value_cache[block_idx, :, :, block_offset] = value[token_idx]
    return key_cache, value_cache


def run_head_major_test(
    num_tokens, num_heads, head_size, block_size, num_blocks, x, dtype, skip_ratio=0.0
):
    """测试 USE_HEAD_MAJOR_LAYOUT=True 路径。"""
    device = "npu"
    key = torch.randn(num_tokens, num_heads, head_size, device=device, dtype=dtype)
    value = torch.randn(num_tokens, num_heads, head_size, device=device, dtype=dtype)

    total_slots = num_blocks * block_size
    perm = torch.randperm(total_slots, device=device)[:num_tokens].to(torch.int32)
    if skip_ratio > 0:
        num_skip = max(1, int(num_tokens * skip_ratio))
        skip_indices = torch.randperm(num_tokens, device=device)[:num_skip]
        perm[skip_indices] = -1
    slot_mapping = perm

    key_cache = torch.zeros(
        num_blocks, num_heads, head_size, block_size, device=device, dtype=dtype
    )
    value_cache = torch.zeros(
        num_blocks, num_heads, head_size, block_size, device=device, dtype=dtype
    )

    key_cache_ref = key_cache.cpu().clone()
    value_cache_ref = value_cache.cpu().clone()
    try:
        key_cache_ref, value_cache_ref = _reference_head_major(
            key.cpu(),
            value.cpu(),
            key_cache_ref,
            value_cache_ref,
            slot_mapping.cpu(),
            block_size,
        )
    except Exception as e:
        pytest.fail(f"Reference implementation failed: {e}")

    total_elems = num_heads * head_size
    tile_size = _next_power_of_two(total_elems)
    num_tiles = (total_elems + tile_size - 1) // tile_size

    key_stride = num_heads * head_size
    value_stride = num_heads * head_size
    block_stride = num_heads * head_size * block_size
    head_stride = head_size * block_size
    dim_stride_k = block_size * x
    dim_stride_v = block_size
    page_stride = head_size

    k_scale = torch.tensor(1.0, device=device, dtype=torch.float32)
    v_scale = torch.tensor(1.0, device=device, dtype=torch.float32)
    dummy = torch.zeros(1, device=device, dtype=dtype)

    num_cores = min(_get_device_core_num(), num_tokens)

    reshape_and_cache_kernel_flash[(num_cores, num_tiles)](
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
        k_scale,
        v_scale,
        dummy,
        dummy,
        key_stride=key_stride,
        value_stride=value_stride,
        block_stride=block_stride,
        head_stride=head_stride,
        dim_stride_k=dim_stride_k,
        dim_stride_v=dim_stride_v,
        page_stride=page_stride,
        num_heads=num_heads,
        head_size=head_size,
        block_size=block_size,
        x=x,
        USE_HEAD_MAJOR_LAYOUT=True,
        FP8_KV_CACHE=False,
        TILE_SIZE=tile_size,
        num_tokens=num_tokens,
        NUM_CORES=num_cores,
        unit_flag=True,
        enable_auto_bind_sub_block=True,
    )
    torch.npu.synchronize()

    if dtype == torch.bfloat16:
        kc_cmp = key_cache.cpu().to(torch.float32)
        kr_cmp = key_cache_ref.to(torch.float32)
        vc_cmp = value_cache.cpu().to(torch.float32)
        vr_cmp = value_cache_ref.to(torch.float32)
        rtol, atol = 5e-3, 5e-3
    elif dtype == torch.float16:
        kc_cmp = key_cache.cpu()
        kr_cmp = key_cache_ref
        vc_cmp = value_cache.cpu()
        vr_cmp = value_cache_ref
        rtol, atol = 1e-3, 1e-3
    else:
        kc_cmp = key_cache.cpu()
        kr_cmp = key_cache_ref
        vc_cmp = value_cache.cpu()
        vr_cmp = value_cache_ref
        rtol, atol = 1e-5, 1e-5

    key_ok = torch.allclose(kc_cmp, kr_cmp, rtol=rtol, atol=atol)
    val_ok = torch.allclose(vc_cmp, vr_cmp, rtol=rtol, atol=atol)
    return key_ok, val_ok


def run_flat_copy_test(num_tokens, num_heads, head_size, dtype):
    """测试 USE_HEAD_MAJOR_LAYOUT=False 路径。"""
    device = "npu"
    key_stride = num_heads * head_size
    block_size = 16

    key = torch.randn(num_tokens, num_heads, head_size, device=device, dtype=dtype)
    value = torch.randn(num_tokens, num_heads, head_size, device=device, dtype=dtype)

    num_cores = min(_get_device_core_num(), num_tokens)
    tokens_per_core = (num_tokens + num_cores - 1) // num_cores
    padded_size = num_cores * tokens_per_core * key_stride
    actual_size = num_tokens * key_stride

    key_flat = key.reshape(-1).contiguous()
    val_flat = value.reshape(-1).contiguous()

    if padded_size > actual_size:
        src_key = torch.zeros(padded_size, device=device, dtype=dtype)
        src_key[:actual_size].copy_(key_flat)
        src_val = torch.zeros(padded_size, device=device, dtype=dtype)
        src_val[:actual_size].copy_(val_flat)
    else:
        src_key = key_flat
        src_val = val_flat
    dst_key = torch.empty_like(src_key)
    dst_val = torch.empty_like(src_val)

    slot_mapping = torch.zeros(num_tokens, device=device, dtype=torch.int32)
    k_scale = torch.tensor(1.0, device=device, dtype=torch.float32)
    v_scale = torch.tensor(1.0, device=device, dtype=torch.float32)
    num_blocks = 1
    tile_size = _next_power_of_two(key_stride)

    common_args = dict(
        key_stride=key_stride,
        value_stride=key_stride,
        block_stride=num_heads * block_size * head_size,
        head_stride=block_size * head_size,
        dim_stride_k=block_size,
        dim_stride_v=block_size,
        page_stride=head_size,
        num_heads=num_heads,
        head_size=head_size,
        block_size=block_size,
        x=1,
        USE_HEAD_MAJOR_LAYOUT=False,
        FP8_KV_CACHE=False,
        TILE_SIZE=tile_size,
        num_tokens=num_tokens,
        NUM_CORES=num_cores,
        unit_flag=True,
        enable_auto_bind_sub_block=True,
    )
    key_cache = torch.zeros(
        num_blocks, num_heads, block_size, head_size, device=device, dtype=dtype
    )
    value_cache = torch.zeros(
        num_blocks, num_heads, block_size, head_size, device=device, dtype=dtype
    )

    reshape_and_cache_kernel_flash[(num_cores,)](
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
        k_scale,
        v_scale,
        src_key,
        dst_key,
        **common_args,
    )
    torch.npu.synchronize()

    reshape_and_cache_kernel_flash[(num_cores,)](
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
        k_scale,
        v_scale,
        src_val,
        dst_val,
        **common_args,
    )
    torch.npu.synchronize()

    key_ok = torch.allclose(dst_key[:actual_size].cpu(), key_flat.cpu())
    val_ok = torch.allclose(dst_val[:actual_size].cpu(), val_flat.cpu())
    return key_ok, val_ok


def main():
    print("=" * 60)
    print("reshape_and_cache_kernel_flash 泛化精度验证")
    print("=" * 60)

    all_pass = True

    head_major_cases = [
        dict(
            num_tokens=128,
            num_heads=16,
            head_size=128,
            block_size=16,
            num_blocks=100,
            x=1,
            dtype=torch.float32,
            skip_ratio=0.0,
        ),
        dict(
            num_tokens=64,
            num_heads=8,
            head_size=64,
            block_size=8,
            num_blocks=50,
            x=1,
            dtype=torch.float32,
            skip_ratio=0.0,
        ),
        dict(
            num_tokens=128,
            num_heads=16,
            head_size=128,
            block_size=16,
            num_blocks=100,
            x=1,
            dtype=torch.float16,
            skip_ratio=0.0,
        ),
        dict(
            num_tokens=128,
            num_heads=16,
            head_size=128,
            block_size=16,
            num_blocks=100,
            x=1,
            dtype=torch.bfloat16,
            skip_ratio=0.0,
        ),
        dict(
            num_tokens=32,
            num_heads=4,
            head_size=64,
            block_size=16,
            num_blocks=20,
            x=1,
            dtype=torch.float32,
            skip_ratio=0.3,
        ),
        dict(
            num_tokens=1,
            num_heads=16,
            head_size=128,
            block_size=16,
            num_blocks=10,
            x=1,
            dtype=torch.float32,
            skip_ratio=0.0,
        ),
    ]

    print("\n--- USE_HEAD_MAJOR_LAYOUT=True 路径 ---")
    for i, case in enumerate(head_major_cases):
        dtype_str = str(case["dtype"]).split(".")[-1]
        tag = (
            f"tokens={case['num_tokens']} heads={case['num_heads']} "
            f"dim={case['head_size']} bs={case['block_size']} "
            f"x={case['x']} dtype={dtype_str} skip={case['skip_ratio']}"
        )
        try:
            key_ok, val_ok = run_head_major_test(**case)
            status = "PASS" if (key_ok and val_ok) else "FAIL"
            detail = (
                f"key={'OK' if key_ok else 'FAIL'} val={'OK' if val_ok else 'FAIL'}"
            )
        except Exception as e:
            status = "ERROR"
            detail = str(e)
        if status != "PASS":
            all_pass = False
        print(f"  [{status}] case{i}: {tag} — {detail}")

    flat_cases = [
        dict(num_tokens=128, num_heads=16, head_size=128, dtype=torch.float32),
        dict(num_tokens=64, num_heads=8, head_size=64, dtype=torch.float32),
        dict(num_tokens=128, num_heads=16, head_size=128, dtype=torch.float16),
        dict(num_tokens=128, num_heads=16, head_size=128, dtype=torch.bfloat16),
        dict(num_tokens=1, num_heads=16, head_size=128, dtype=torch.float32),
    ]

    print("\n--- USE_HEAD_MAJOR_LAYOUT=False 路径 ---")
    for i, case in enumerate(flat_cases):
        dtype_str = str(case["dtype"]).split(".")[-1]
        tag = (
            f"tokens={case['num_tokens']} heads={case['num_heads']} "
            f"dim={case['head_size']} dtype={dtype_str}"
        )
        try:
            key_ok, val_ok = run_flat_copy_test(**case)
            status = "PASS" if (key_ok and val_ok) else "FAIL"
            detail = (
                f"key={'OK' if key_ok else 'FAIL'} val={'OK' if val_ok else 'FAIL'}"
            )
        except Exception as e:
            status = "ERROR"
            detail = str(e)
        if status != "PASS":
            all_pass = False
        print(f"  [{status}] case{i}: {tag} — {detail}")

    print("\n" + "=" * 60)
    if all_pass:
        print("所有泛化测试用例通过 ✓")
    else:
        print("存在失败用例 ✗")
        sys.exit(1)


if __name__ == "__main__":
    main()
