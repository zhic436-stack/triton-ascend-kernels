# AddRmsNorm

本目录提供面向 Ascend 910C 的 Triton-Ascend AddRmsNorm 实现。生产入口支持
连续 rank-2/rank-3 FP16/BF16 输入与 `gamma=[H]`，返回归一化输出、FP32
`rstd` 和残差相加结果。

## 目录

- `kernel/add_rms_norm.py`：Triton-Ascend 生产实现。
- `docs/design.md`：接口、归约所有权、运行时分桶和无 fallback 边界。
- `tests/test_add_rms_norm.py`：确定性精度与合同边界测试。
- `tests/test_add_rms_norm_precision_l1.py`：测试侧商用双标杆 L1 精度工具。

## 验证

在本贡献目录执行：

```bash
python -m py_compile kernel/add_rms_norm.py tests/test_add_rms_norm_precision_l1.py tests/test_add_rms_norm.py
pytest -sv tests/test_add_rms_norm.py
```

测试显式要求可用的 Ascend NPU；full-rank gamma 会明确拒绝，不会转入其他实现。
