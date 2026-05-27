# kda_gate_fwd_kernel

## 1. 算子简介

`kda_gate_fwd_kernel` 用于 KDA attention 前向路径中的逐元素门控计算，核心语义如下：

```text
y[t, h, d] = -exp(A[h]) * softplus(g[t, h, d] + g_bias[h, d], beta, threshold)
```

其中 `g_bias` 为可选输入；中间计算统一提升到 `float32`，最终按输出张量 dtype 回写。

## 2. 目录说明

```text
boxw987/
├── docs/
│   ├── design.md
│   └── assets/
├── kernel/
│   └── src/triton_ascend_kernels/attention/kda_gate_fwd.py
├── tests/
│   ├── attention/
│   │   ├── test_kda_gate_fwd.py
│   │   └── test_kda_gate_fwd_kernel_task_profile.py
│   └── conftest.py
└── README.md
```

## 3. 对外接口

当前提交包含三个入口：

- `kda_gate_fwd_kernel`
  - 面向官方任务资产的原始 Triton kernel 调用方式，支持显式 `grid` 与序列化 `input_data`
- `launch_kda_gate_fwd`
  - 面向平铺缓冲区 `[buffer_rows, H * D]` 的 Host 封装，显式区分有效行数 `T` 与底层缓冲区行数
- `fused_kda_gate`
  - 面向上层调用的封装接口，负责展平前导维并将输出还原为 `[..., H, D]`

## 4. 测试覆盖

当前测试覆盖以下场景：

- 无 bias 功能正确性
- 有 bias 功能正确性
- `bfloat16` 输入精度
- 含 padded rows 的平铺缓冲区场景
- 官方 `.pt` 任务资产回放
- 官方任务资产 profiling 入口

## 5. 测试方式

从仓库根目录执行：

```bash
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
pytest -m functiontest \
  competitions/04_tasks/01_community-task/2026/tasklists/03-33-kda_gate_fwd_kernel/boxw987/tests/attention/test_kda_gate_fwd.py -q

pytest -m functiontest \
  competitions/04_tasks/01_community-task/2026/tasklists/03-33-kda_gate_fwd_kernel/boxw987/tests/attention/test_kda_gate_fwd_kernel_task_profile.py -q \
  --ptfile_path /path/to/test_kda_gate_fwd_kernel_v2.pt

pytest -m perftest \
  competitions/04_tasks/01_community-task/2026/tasklists/03-33-kda_gate_fwd_kernel/boxw987/tests/attention/test_kda_gate_fwd_kernel_task_profile.py -q \
  --ptfile_path /path/to/test_kda_gate_fwd_kernel_v2.pt
```

`test_kda_gate_fwd_kernel_v2.pt` 不随仓库提交。可通过 `--ptfile_path` 或环境变量 `TRITON_ASCEND_PTFILE_PATH` 提供。

## 6. 说明

- `tests/conftest.py` 会将 `kernel/src` 自动加入 `sys.path`，无需额外安装本地包。
- 设计文档位于 [docs/design.md](docs/design.md)。
