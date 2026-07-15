# MRoPE

本目录提供面向 Ascend 910C 的 Triton-Ascend MRoPE/RoPE 实现。生产入口
`mrope` 支持任务约定的二维 BF16 query/key、INT64 positions、half/interleave
旋转模式，以及 default/interleave cache 模式。

## 目录

- `kernel/mrope.py`：Triton-Ascend 生产实现。
- `docs/design.md`：接口、数据流、运行时分桶和无 fallback 边界。
- `tests/test_mrope.py`：确定性精度与合同覆盖。
- `tests/test_mrope_precision_l1.py`：测试侧商用双标杆 L1 精度工具。

## 验证

在本贡献目录执行：

```bash
python -m py_compile kernel/mrope.py tests/test_mrope_precision_l1.py tests/test_mrope.py
pytest -sv tests/test_mrope.py
```

测试显式要求可用的 Ascend NPU，不会回退到 CPU 执行生产算子。
