#!/bin/bash
set -e

echo "================================================"
echo "DiffusionAttention Triton Ascend 性能测试"
echo "================================================"
# 使用示例:
#   ./sample.sh all                    # 采集所有模式 (non-gqa + gqa)
#   ./sample.sh non-gqa                # 仅采集非 GQA
#   ./sample.sh gqa                    # 仅采集 GQA
#   ./sample.sh non-gqa triton         # 采集非 GQA 的 Triton 实现
#   ./sample.sh non-gqa npu            # 采集非 GQA 的 torch_npu 实现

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
    echo "[Warmup] python test_profile_single.py ${scenario} ${backend} ${shape}"
    python test_profile_single.py "${scenario}" "${backend}" "${shape}"

    # 按进程全采集
    msprof --export=on --task-time=on --output="${OUTPUT_PATH}" python test_profile_single.py "${scenario}" "${backend}" "${shape}"

    if [ "${backend}" = "triton" ]; then
        # 按 kernel name 采集 (triton)
        echo "backend is triton"
        msprof op --kernel-name=diffusion_attention_fwd_kernel --output="${OUTPUT_PATH}" python test_profile_single.py "${scenario}" "${backend}" "${shape}"
    else
        # 按 kernel name 采集 (npu)
        echo "backend is npu"
        msprof op --kernel-name=FlashAttentionScore --output="${OUTPUT_PATH}" python test_profile_single.py "${scenario}" "${backend}" "${shape}"
    fi

    chmod -R 755 "${OUTPUT_PATH}" && echo "755 权限已添加"
}

case $MODE in
    non-gqa)
        run_scenario "non-gqa" "(1,4,64,64)" "${BACKEND}"
        run_scenario "non-gqa" "(2,16,256,64)" "${BACKEND}"
        run_scenario "non-gqa" "(4,32,1024,128)" "${BACKEND}"
        ;;
    gqa)
        run_scenario "gqa" "(1,4,64,64)" "${BACKEND}"
        run_scenario "gqa" "(2,16,256,64)" "${BACKEND}"
        run_scenario "gqa" "(4,32,1024,128)" "${BACKEND}"
        ;;
    all)
        run_scenario "non-gqa" "(4,32,1024,128)" "${BACKEND}"
        sleep 5
        run_scenario "gqa" "(4,32,1024,128)" "${BACKEND}"
        ;;
    *)
        echo "未知模式: ${MODE}，支持的模式: non-gqa | gqa | all"
        exit 1
        ;;
esac

echo "=====================结束测试====================="
