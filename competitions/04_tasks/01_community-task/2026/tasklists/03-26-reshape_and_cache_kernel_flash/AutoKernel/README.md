# reshape_and_cache_kernel_flash

## 算子简介

`reshape_and_cache_kernel_flash` 是 vLLM v1 推理框架中用于将新生成的 Key/Value 数据写入分页 KV Cache 的 Triton 算子。本项目将该算子适配至昇腾 NPU 平台（Atlas A2/A3），在保持功能一致的前提下进行性能优化。

## 功能说明

- 将 `[num_tokens, num_heads, head_size]` 形状的 Key/Value 写入分页缓存
- 支持 Head-Major 和 Non-Head-Major 两种缓存布局
- 支持 FP8 量化 KV Cache（通过 k_scale/v_scale 缩放）
- 支持 padding token 跳过（slot_mapping 为负值时忽略）

## 限制与约束

- 适配硬件：Atlas A2/A3 训练系列产品
- 依赖 CANN 8.5.0、triton-ascend 3.2.0、torch-npu
- 支持 Triton-Ascend API 已支持的数据类型

## 使用方法

### 精度测试

```bash
source /usr/local/Ascend/cann/set_env.sh
cd tests/
python test_reshape_and_cache_kernel_flash.py
```

### 性能测试

```bash
source /usr/local/Ascend/cann/set_env.sh
cd tests/
pytest -m perftest test_reshape_and_cache_kernel_flash.py --ptfile_path reshape_and_cache_test_v2.pt
```

性能结果查看：测试完成后在 `tests/result_dir/` 下查看 `kernel_details.csv` 中的 `Duration(us)` 列。
