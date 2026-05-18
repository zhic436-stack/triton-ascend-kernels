#!/bin/bash

# 定义所有 (BLOCK_M, BLOCK_N, BLOCK_K) 组合
configs=(
"32,32,32"
"64,64,64"
"128,128,128"
"128,128,256"
"128,128,512"
"256,256,512"
)

# 循环遍历每一组
for cfg in "${configs[@]}"; do
    # 拆分出 M N K
    IFS=',' read -r BLOCK_M BLOCK_N BLOCK_K <<< "$cfg"

    echo "=================================================="
    echo "Running: BLOCK_M=$BLOCK_M  BLOCK_N=$BLOCK_N  BLOCK_K=$BLOCK_K"
    echo "=================================================="

    # 执行 profiling 命令（替换变量）
    msprof op --output=/home/workspace/profiling/ python tests/test_addmm.py $1 1 $BLOCK_M $BLOCK_N $BLOCK_K

    echo -e "\n✅ 完成\n"
done
