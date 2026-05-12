#!/bin/bash
set -e

cd /workspace/user_data/competitions/04_tasks/01_community-task/2026/tasklists/03-23-_fwd_kernel_stage1

echo "========================================"
echo "  ① 官方精度测试"
echo "========================================"
pytest tests/test__fwd_kernel_stage1.py -v -m functiontest \
    --ptfile_path tests/test__fwd_kernel_stage1_v3.pt

echo ""
echo "========================================"
echo "  ② 官方性能测试（生成 Profiling 数据）"
echo "========================================"
rm -rf result_dir
pytest tests/test__fwd_kernel_stage1.py -v -m perftest \
    --ptfile_path tests/test__fwd_kernel_stage1_v3.pt

echo ""
echo "========================================"
echo "  ③ Profiling 片上时间解析"
echo "========================================"
python3 parse_profiling.py

echo ""
echo "========================================"
echo "  ④ 泛化测试（全部）"
echo "========================================"
pytest tests/test__fwd_kernel_stage1_general.py -v
