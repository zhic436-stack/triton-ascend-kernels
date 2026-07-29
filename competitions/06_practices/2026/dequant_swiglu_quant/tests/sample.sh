#!/bin/bash
set -e

echo "================================================"
echo "DequantSwigluQuant Triton Ascend 性能测试"
echo "================================================"
# 使用示例:
#   ./sample.sh all                # 采集所有模式 (dynamic + static)
#   ./sample.sh dynamic            # 仅采集动态量化
#   ./sample.sh static             # 仅采集静态量化
#   ./sample.sh dynamic triton     # 采集动态量化的 Triton 实现
#   ./sample.sh dynamic npu        # 采集动态量化的 torch_npu 实现

if [ -z "$1" ]; then
    MODE="all"
else
    MODE="$1"
fi

BACKEND="$2" # npu/triton

echo "测试模式: ${MODE}"
echo "=====================开始测试====================="

run_scenario() {
    local scenario=$1
    local shape=$2
    local backend=$3
    local OUTPUT_PATH="prof/${scenario}/$backend/${shape}"

    echo ""
    echo "--- 场景: ${scenario}, Shape: ${shape}, backend: ${backend} ---"

    mkdir -p "${OUTPUT_PATH}"

    # Warmup: 排除 kernel 编译时间
    echo "[Warmup] python3 test_profile_single.py ${scenario} ${backend} ${shape}"
    python3 test_profile_single.py "${scenario}" "${backend}" "${shape}"

    # 按进程全采集
    msprof --export=on --task-time=on --output="$OUTPUT_PATH" python3 test_profile_single.py "${scenario}" "${backend}" "${shape}"

    if [ "${backend}" = "triton" ]; then
        # 按 kernel name 采集 (triton)
        echo "backend is triton"
        msprof op --kernel-name=dequant_swiglu_quant --output="$OUTPUT_PATH" python3 test_profile_single.py "${scenario}" "${backend}" "${shape}"
    else
        # 按 kernel name 采集 (npu)
        echo "backend is npu"
        msprof op --kernel-name=DequantSwigluQuant* --output="$OUTPUT_PATH" python3 test_profile_single.py "${scenario}" "${backend}" "${shape}"
    fi

    chmod -R 755 "$OUTPUT_PATH" && echo "755 权限已添加"
}

case $MODE in
    dynamic)
        # 注意第二维hidden * 2才是真正的x输入
        run_scenario "dynamic" "(128,512)" "${BACKEND}"
        run_scenario "dynamic" "(1024,1024)" "${BACKEND}"
        run_scenario "dynamic" "(4096,4096)" "${BACKEND}"
        ;;
    static)
        run_scenario "static" "(128,512)" "${BACKEND}"
        run_scenario "static" "(1024,1024)" "${BACKEND}"
        run_scenario "static" "(4096,4096)" "${BACKEND}"
        ;;
    all)
        run_scenario "dynamic" "(4096,4096)" "${BACKEND}"
        sleep 5
        run_scenario "static" "(4096,4096)" "${BACKEND}"
        ;;
    *)
        echo "未知模式: ${MODE}，支持的模式: dynamic | static | all"
        exit 1
        ;;
esac

echo "=====================结束测试====================="
