#!/bin/bash

# MSELoss 测试启动脚本
# 用于配置环境并运行测试

echo "================================================"
echo "MSELoss Triton Ascend 测试环境配置"
echo "================================================"

# 配置 CANN 环境
echo ">>> 配置 CANN 环境..."
# 自定义添加 CANN 环境配置脚本
# if [ -f "/root/xxxx/my_env.sh" ]; then
#     source /root/xxxx/my_env.sh
# else
#     echo "ERROR: 未找到 set_env.sh"
#     exit 1
# fi

# 激活 conda 环境
echo ">>> 激活 conda ascend 环境..."
# 自定义添加 conda 环境激活脚本
# source /root/miniconda3/etc/profile.d/conda.sh
# conda activate ascend

# 运行测试
echo ""
echo "================================================"
echo "开始运行精度测试"
echo "================================================"
echo ""

python3 test_accuracy_mse_loss.py

echo ""
echo "================================================"
echo "开始运行性能测试"
echo "================================================"
echo ""

python3 test_benchmark_mse_loss.py

echo ""
echo "================================================"
echo "测试完成"
echo "================================================"
