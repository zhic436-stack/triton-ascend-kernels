import glob
import json
import os


def main():
    result_dir = "./result_dir"
    if not os.path.exists(result_dir):
        print("❌ result_dir 不存在，性能测试可能没生成")
        return

    subdirs = [d for d in glob.glob(os.path.join(result_dir, "*")) if os.path.isdir(d)]
    subdirs.sort(key=lambda x: os.path.getmtime(x), reverse=True)
    if not subdirs:
        print("❌ result_dir 为空")
        return

    latest = subdirs[0]
    print(f"解析目录: {os.path.basename(latest)}")

    json_files = []
    for root, _, files in os.walk(latest):
        for f in files:
            if f.endswith(".json"):
                json_files.append(os.path.join(root, f))
    print(f"找到 {len(json_files)} 个 json 文件")

    kernel_times = []
    for jf in json_files:
        try:
            with open(jf, "r") as fp:
                data = json.load(fp)
        except Exception as e:
            print(f"解析文件失败 {jf}: {e}")
            continue

        events = []
        if isinstance(data, dict):
            events = data.get("traceEvents", [])
        elif isinstance(data, list):
            events = data

        for e in events:
            if not isinstance(e, dict):
                continue
            name = e.get("name", "")
            dur = e.get("dur", e.get("duration", 0))
            if dur and dur > 0:
                n_lower = name.lower()
                if any(k in n_lower for k in ["kernel", "stage1", "triton", "decode"]):
                    kernel_times.append((name, dur))

    if not kernel_times:
        print("❌ 未找到 kernel 时间记录")
        return

    kernel_times.sort(key=lambda x: x[1])

    sep = "=" * 60
    print(f"\n{sep}")
    print("Top 10 Kernel (按片上时间升序):")
    for i, (name, dur) in enumerate(kernel_times[:10]):
        mark = ">>>" if i == 0 else "   "
        print(f"{mark} {i+1:<3} {name[:55]:<58} {dur:.3f} us")

    fastest = kernel_times[0][1]
    print(f"\n{sep}")
    print(f"🎯 最快 kernel 片上时间: {fastest:.3f} us")
    print(f"🎯 验收目标: <= 2.812 us")
    if fastest <= 2.812:
        print("�� 性能达标！")
    else:
        print(f"⚠️  未达标，差距: {fastest/2.812:.1f}x")
    print(f"{sep}")


if __name__ == "__main__":
    main()
