import os
from typing import Dict, List, Tuple
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parents[1]))

import torch
from kernel.ascend_quant import quant_per_channel, quant_per_tensor

DEVICE = None
if torch.cuda.is_available():
    DEVICE = "cuda:0"
elif hasattr(torch, "npu") and torch.npu.is_available():
    DEVICE = "npu:0"
else:
    DEVICE = "cpu"


# ---------- 辅助函数 ----------
def get_qrange(dst_type: str) -> Tuple[int, int]:
    if dst_type == "INT8":
        return -128, 127
    elif dst_type == "UINT8":
        return 0, 255
    elif dst_type == "INT32":
        return -2147483648, 2147483647
    else:
        raise ValueError(f"Unsupported dtype: {dst_type}")


def compute_error_int(pred: torch.Tensor, true: torch.Tensor) -> Dict[str, float]:
    """计算两个整数张量之间的误差（绝对误差、相对误差等）"""
    if pred.numel() == 0:
        return {
            "max_abs_err": 0,
            "mean_abs_err": 0,
            "max_rel_err": 0,
        }
    pred = pred.to(torch.int32)
    true = true.to(torch.int32)
    abs_err = torch.abs(pred - true).float()
    max_abs_err = torch.max(abs_err).item()
    mean_abs_err = torch.mean(abs_err).item()
    # 相对误差：避免除零，分母取绝对值加1
    norm = torch.abs(true).float() + 1.0
    rel_err = abs_err / norm
    max_rel_err = torch.max(rel_err).item()

    return {
        "max_abs_err": max_abs_err,
        "mean_abs_err": mean_abs_err,
        "max_rel_err": max_rel_err,
    }


# ---------- Torch/NPU 参考实现 ----------
_TORCH_DTYPE_MAP = {"INT8": torch.qint8, "UINT8": torch.quint8, "INT32": torch.qint32}
_NPU_DTYPE_MAP = {"INT8": torch.qint8, "UINT8": torch.quint8, "INT32": torch.int32}
_ZP_DTYPE_MAP = {"INT8": torch.int8, "UINT8": torch.uint8, "INT32": torch.int32}


def run_torch_quantize(case: Dict, device: str = "cpu") -> torch.Tensor:
    """使用 torch 原生量化作为参考 (CPU/GPU)"""
    x = case["x"].to(device)
    torch_dtype = _TORCH_DTYPE_MAP[case["dst_type"]]

    if case["type"] == "per_tensor":
        q_tensor = torch.quantize_per_tensor(
            x.float(), case["scale"], case["zero_point"], torch_dtype
        )
    else:
        q_tensor = torch.quantize_per_channel(
            x.float(),
            case["scales"].to(device),
            case["zero_points"].to(device),
            case["axis"],
            torch_dtype,
        )
    return q_tensor.int_repr().cpu()


def run_npu_quantize(case: Dict, device: str = "npu:0") -> torch.Tensor:
    """使用 torch_npu.npu_quantize 作为参考 (NPU, div_mode=True)

    公式: result = input / scales + zero_points, 与 Triton kernel 公式一致
    """
    import torch_npu

    x = case["x"].to(device)
    npu_dtype = _NPU_DTYPE_MAP[case["dst_type"]]
    zp_dtype = _ZP_DTYPE_MAP[case["dst_type"]]

    if case["type"] == "per_tensor":
        # per_tensor 量化为 per_channel 的特例: scales/zero_points 沿最后一维广播
        axis = -1
        axis_len = x.shape[axis]
        scales = torch.full((axis_len,), case["scale"], device=device, dtype=x.dtype)
        zero_points = torch.full(
            (axis_len,), case["zero_point"], device=device, dtype=zp_dtype
        )
    else:
        axis = case["axis"]
        scales = case["scales"].to(device)
        zero_points = case["zero_points"].to(device)

    out = torch_npu.npu_quantize(
        x, scales, zero_points, npu_dtype, axis=axis, div_mode=True
    )
    return out.cpu()


# ---------- 单 case 测试 ----------
def test_one_case(
    case: Dict, refs: List[str], verbose: bool = False
) -> Dict[str, Dict]:
    """运行 triton kernel 并与多个参考实现对比"""
    x = case["x"].to(DEVICE)
    dst_type = case["dst_type"]

    # 1. 运行 Triton kernel
    if case["type"] == "per_tensor":
        triton_out = quant_per_tensor(x, case["scale"], case["zero_point"], dst_type)
    else:
        triton_out = quant_per_channel(
            x,
            case["scales"].to(DEVICE),
            case["zero_points"].to(DEVICE),
            dst_type,
            case["axis"],
        )

    triton_cpu = triton_out.cpu()
    results = {}

    # 2. 对比 CPU ground truth
    results["cpu_gt"] = compute_error_int(triton_cpu, case["gt"])

    # 3. 对比 torch 原生量化 (GPU/CPU)
    if "torch" in refs:
        torch_dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        try:
            torch_out = run_torch_quantize(case, torch_dev)
            results["torch"] = compute_error_int(triton_cpu, torch_out)
        except Exception as e:
            results["torch"] = {"error": str(e)}

    # 4. 对比 torch_npu 量化 (NPU)
    if "npu" in refs:
        try:
            npu_out = run_npu_quantize(case)
            results["npu"] = compute_error_int(triton_cpu, npu_out)
        except Exception as e:
            results["npu"] = {"error": str(e)}

    return results


# ---------- 精度测试 ----------
def run_precision_tests(pt_file: str, max_cases: int = None, verbose: bool = False):
    if not os.path.exists(pt_file):
        raise FileNotFoundError(f"File not found: {pt_file}")
    test_cases = torch.load(pt_file, map_location="cpu")
    if max_cases is not None:
        test_cases = test_cases[:max_cases]

    # 确定可用的参考实现
    refs = []
    if torch.cuda.is_available():
        refs.append("torch")
    if hasattr(torch, "npu") and torch.npu.is_available():
        refs.append("npu")

    print(f"Device: {DEVICE}, References: cpu_gt{''.join(', ' + r for r in refs)}")

    passed = 0
    failed = 0
    failed_details = []

    # 累计各参考的误差统计
    ref_stat = {"match": 0, "mismatch": 0, "errors": 0, "max_abs_err": 0.0}
    ref_stats = {r: ref_stat for r in refs}

    for idx, case in enumerate(test_cases):
        results = test_one_case(case, refs, verbose=verbose)

        # 检查与 CPU GT 的一致性
        cpu_err = results["cpu_gt"]
        ok = cpu_err["max_abs_err"] == 0
        if ok:
            passed += 1
        else:
            failed += 1
            failed_details.append((idx, case, cpu_err))
            info = f"shape={case['shape']}, type={case['type']}, dst={case['dst_type']}"
            if case["type"] == "per_tensor":
                info += f", scale={case['scale']}, zp={case['zero_point']}"
            print(f"❌ Case {idx} vs CPU_GT: {info}, err={cpu_err}")

        # 统计各参考对比结果
        for ref_name in refs:
            ref_err = results[ref_name]
            if "error" in ref_err:
                ref_stats[ref_name]["errors"] += 1
                print(f"⚠️  Case {idx} vs {ref_name}: ERROR - {ref_err['error']}")
            elif ref_err["max_abs_err"] == 0:
                ref_stats[ref_name]["match"] += 1
            else:
                ref_stats[ref_name]["mismatch"] += 1
                ref_stats[ref_name]["max_abs_err"] = max(
                    ref_stats[ref_name]["max_abs_err"], ref_err["max_abs_err"]
                )
                if verbose:
                    print(
                        f"  Case {idx} vs {ref_name}: max_abs_err={ref_err['max_abs_err']}"
                    )

    print(f"\n===== Precision Summary =====")
    print(f"Total: {len(test_cases)} | Passed (vs CPU_GT): {passed} | Failed: {failed}")
    if failed_details:
        print("Failed case indices:", [idx for idx, _, _ in failed_details])
    else:
        print("All precision tests passed!")

    # 打印各参考对比总结
    for ref_name in refs:
        stats = ref_stats[ref_name]
        print(f"\n--- vs {ref_name} ---")
        print(
            f"  Match: {stats['match']}, Mismatch: {stats['mismatch']}, Errors: {stats['errors']}"
        )
        if stats["mismatch"] > 0:
            print(f"  Max absolute error: {stats['max_abs_err']}")

    return passed, failed, failed_details


# ---------- 主入口 ----------
if __name__ == "__main__":
    PT_FILE = "quant_test_data.pt"  # 请确保文件存在

    # 1. 精度测试
    _ = run_precision_tests(PT_FILE, max_cases=None, verbose=False)
