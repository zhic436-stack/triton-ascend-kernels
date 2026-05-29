import csv
import glob


def print_perf_result(result_dir="./result_dir", target_us=11.457):
    op_files = glob.glob(f"{result_dir}/*/ASCEND_PROFILER_OUTPUT/op_statistic.csv")
    if not op_files:
        print("[WARN] 未找到 profiling 结果文件")
        return
    with open(op_files[0]) as f:
        rows = list(csv.reader(f))
    if len(rows) <= 1:
        print("[WARN] profiling 结果为空")
        return
    row = rows[1]
    avg = float(row[6])
    status = "\u2705 \u8fbe\u6807" if avg <= target_us else "\u274c \u672a\u8fbe\u6807"
    print("\n" + "=" * 60)
    print("\u6027\u80fd\u6d4b\u8bd5\u7ed3\u679c:")
    print(f"  \u7b97\u5b50\u540d\u79f0: {row[1]}")
    print(f"  \u8c03\u7528\u6b21\u6570: {row[3]}")
    print(f"  Avg Duration: {row[6]} us")
    print(f"  Min Duration: {row[5]} us")
    print(f"  Max Duration: {row[7]} us")
    print(f"  \u76ee\u6807: {target_us} us  {status} (avg={avg:.3f}us)")
    print("=" * 60)
