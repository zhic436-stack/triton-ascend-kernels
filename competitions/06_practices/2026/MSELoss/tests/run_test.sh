#!/bin/bash

# MSELoss 测试启动脚本，采集指定shape的性能数据
# 用法: ./run_test.sh [shape]
# 示例: ./run_test.sh "(1024,128)" # 不能带空格

set -e

# 默认 shape
DEFAULT_SHAPE="(1024,1024)"
OUTPUT_PATH="prof"
ONE_SHAPE=1 # 1-单个shape；0-多shape与torch对比
BACKEND="triton" # triton/torch

echo "================================================"
echo "MSELoss Triton Ascend 性能测试"
echo "================================================"

# 解析命令行参数
if [ -z "$1" ]; then
    SHAPE="${DEFAULT_SHAPE}"
else
    SHAPE="$1"
fi

echo "测试 Shape: ${SHAPE}"

# 运行测试
echo "=====================开始测试====================="

if [ $ONE_SHAPE -eq 1 ]; then
    OUTPUT_PATH="$OUTPUT_PATH/$SHAPE"
    mkdir -p $OUTPUT_PATH
    # 先跑一遍排除编译时间的影响
    python3 test_benchmark_mse_loss_OneShape.py "${SHAPE}" $BACKEND
    # 按kernel采集，triton
    # msprof op --kernel-name=mse_loss_kernel_mean --output=$OUTPUT_PATH python3 test_benchmark_mse_loss_OneShape.py "${SHAPE}" $BACKEND
    # 按kernel采集，torch
    # msprof op --kernel-name=MSELossV2_float32_mean_optional_31_mix_aiv --output=$OUTPUT_PATH python3 test_benchmark_mse_loss_OneShape.py "${SHAPE}" $BACKEND
    # 不按kernel采集，仿真流水，triton/torch
    # msprof op simulator --output=$OUTPUT_PATH --soc-version=Ascend910B3 python3 test_benchmark_mse_loss_OneShape.py "${SHAPE}" $BACKEND
    # 按进程采集，triton/torch
    msprof --export=on --task-time=on --output=$OUTPUT_PATH python3 test_benchmark_mse_loss_OneShape.py "${SHAPE}" $BACKEND
    chmod -R 755 $OUTPUT_PATH && echo "755 权限已添加"
else
    python3 test_benchmark_mse_loss.py
fi

echo "=====================结束测试====================="
