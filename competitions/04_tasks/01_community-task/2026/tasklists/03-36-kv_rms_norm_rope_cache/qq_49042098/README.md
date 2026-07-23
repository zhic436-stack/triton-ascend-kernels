# KvRmsNormRopeCache

本目录提供面向 Ascend 910C 的 Triton-Ascend KvRmsNormRopeCache 实现。
生产入口融合 KV 拆分、RMSNorm、RoPE 和原位 cache 更新，按运行时 batch、
sequence 与 Vector Core 元数据选择同后端 kernel 路径。

## 目录

- `kernel/kv_rms_norm_rope_cache.py`：Triton-Ascend 生产实现。
- `docs/design.md`：接口、cache 所有权、分桶和无 fallback 边界。
- `tests/test_kv_rms_norm_rope_cache.py`：确定性精度与合同覆盖。
- `tests/test_kv_rms_norm_rope_cache_precision_l1.py`：测试侧商用双标杆 L1 精度工具。

## 验证

在本贡献目录执行：

```bash
python -m py_compile kernel/kv_rms_norm_rope_cache.py tests/test_kv_rms_norm_rope_cache_precision_l1.py tests/test_kv_rms_norm_rope_cache.py
pytest -sv tests/test_kv_rms_norm_rope_cache.py
```

测试显式要求可用的 Ascend NPU；生产路径不会调用 vendor whole-op 或 CPU fallback。
