# DynamicQuant

本目录提供面向 Ascend 910C 的 Triton-Ascend DynamicQuant 实现。生产入口
`dynamic_quant` 支持连续 rank-2/rank-3 FP16/BF16 输入，输出 INT8 存储的
量化值与 FP32 scale，并支持任务合同中的逻辑 INT4 模式。

## 目录

- `kernel/dynamic_quant.py`：Triton-Ascend 生产实现。
- `docs/design.md`：接口、量化公式、shape 分桶和无 fallback 边界。
- `tests/test_dynamic_quant.py`：确定性精度与合同边界测试。
- `tests/test_dynamic_quant_precision_l1.py`：测试侧商用双标杆 L1 精度工具。

## 验证

在本贡献目录执行：

```bash
python -m py_compile kernel/dynamic_quant.py tests/test_dynamic_quant_precision_l1.py tests/test_dynamic_quant.py
pytest -sv tests/test_dynamic_quant.py
```

测试显式要求可用的 Ascend NPU，不会用 CPU 或 vendor whole-op 替代生产实现。
