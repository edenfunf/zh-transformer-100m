"""从逐次计时记录复算解码加速、两轮引擎对比、续写延迟和批量吞吐。"""
from collections import Counter, defaultdict
import csv
from pathlib import Path
from statistics import median

import numpy as np

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE / name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def percentile(values, p):
    x = sorted(values)
    z = p * (len(x) - 1)
    i = int(z)
    return x[i] + (z - i) * (x[min(i + 1, len(x) - 1)] - x[i])


def paired_speed(filename, comparisons):
    groups = defaultdict(list)
    for row in read(filename):
        groups[row["id"]].append(row)
    assert len(groups) == 24
    for pair in groups.values():
        assert [r["round"] for r in pair] == ["1", "2"]
        assert pair[0]["order"].split() == pair[1]["order"].split()[::-1]

    def elapsed(name):
        # 每个开头计时两次，先在同一个开头内取平均，避免把 24 条当成 48 条。
        return np.array([sum(float(r[name + "_ms"]) for r in pair) / 2 for pair in groups.values()])

    draws = np.random.default_rng(5070).integers(24, size=(10000, 24))
    for before, after in comparisons:
        a, b = elapsed(before), elapsed(after)
        scale = a / b
        low, high = np.percentile(np.median(scale[draws], axis=1), [2.5, 97.5])
        print(f"{before} → {after}  {median(a):.2f} → {median(b):.2f} ms，"
              f"配对 {median(scale):.3f} 倍，按开头重采样 95% 区间 [{low:.3f}, {high:.3f}]")


def main():
    paired_speed("../decode.csv", [("gpu_dynamic", "gpu_static"), ("gpu_static", "gpu_graph")])
    paired_speed("../fusion.csv", [("base", key) for key in ("rope", "attention", "both")])
    paired_speed("native.csv", [("native_gqa", "hand_written")])
    for path in ("own", "transformers", "llama", "own_fixed"):
        times = [r for r in read("engines.csv") if r["protocol"] == "confirm" and r["path"] == path]
        assert len(times) == 30
        print("引擎复测", path, [round(median(float(r[k]) for r in times), 3)
                               for k in ("prefill_ms", "decode_32_ms", "total_ms")])

    rows = read("roofline.csv")
    assert len(rows) == 16
    # 复制 256 MiB 要读一次、写一次，两边都计入带宽。
    bandwidth = 2 * 256 * 2**20 / median(float(x["copy_ms"]) for x in rows) / 1e6
    tflops = 2 * 4096**3 / median(float(x["sgemm_ms"]) for x in rows) / 1e9
    print(f"复制 {bandwidth:.2f} GB/s，矩阵乘 {tflops:.2f} TFLOP/s")

    paired = defaultdict(dict)
    for x in read("engines.csv"):
        # 这张表里还有复测和额外的优化实验。这里只算首轮的 30 组，避免把几轮结果混在一起。
        if x["protocol"] != "host":
            continue
        pre, dec, total = (float(x[k]) for k in ("prefill_ms", "decode_32_ms", "total_ms"))
        assert abs(pre + dec - total) < 1e-5
        paired[x["round"]][x["path"]] = (pre, dec, total)
    assert len(paired) == 30
    for name in ("own", "transformers", "llama"):
        a, b, c = (median(values) for values in zip(*(r[name] for r in paired.values())))
        # 每轮先除以我们在同一轮的解码耗时，再取中位数。这样保留了同轮配对。
        ratio = median(r[name][1] / r["own"][1] for r in paired.values())
        print(f"{name} 预填 {a:.2f} ms，解码 {b:.2f} ms，总计 {c:.2f} ms，解码耗时比 {ratio:.3f}")

    req = read("requests.csv")
    assert len(req) == 192 and sum(int(x["tokens"]) for x in req) == 7845
    # 有两条第一步就输出了 EOS。总耗时照算，首个 token 的延迟留空，不能当成 0 ms。
    assert all(bool(x["ttft_ms"]) == (int(x["tokens"]) > 0) for x in req)
    assert all(bool(x["tpot_ms"]) == (int(x["tokens"]) > 1) for x in req)
    for key in ("ttft_ms", "tpot_ms", "total_ms"):
        xs = [float(x[key]) for x in req if x[key]]
        print(key, len(xs), [round(percentile(xs, p), 3) for p in (.5, .95, .99)])

    groups = defaultdict(list)
    for x in read("batches.csv"):
        groups[(x["batch"], x["input"])].append(x)
    assert len(groups) == 24 and len(read("matrix.csv")) == 24
    for row in read("matrix.csv"):
        xs = groups[(row["batch"], row["input"])]
        assert len(xs) == len({x["round"] for x in xs}) == 100
        for key, raw in (("ttft", "ttft_ms"), ("tpot", "tpot_ms"), ("total", "batch_ms")):
            for q in (50, 95, 99):
                observed = percentile([float(x[raw]) for x in xs], q / 100)
                assert abs(observed - float(row[f"{key}_p{q}_ms"])) < .000051
        tps = int(row["batch"]) * 32 * len(xs) * 1000 / sum(float(x["batch_ms"]) for x in xs)
        assert abs(tps - float(row["decisions_per_s"])) < .0051
        peak = max(int(x["estimated_peak_bytes"]) for x in xs) / 2**20
        assert abs(peak - float(row["estimated_peak_mib"])) < .0051
    assert Counter(x["batch"] for x in read("full-context.csv")) == {k: 100 for k in ("1", "2", "4", "8")}
    print("24 组批量数据的分位数、吞吐量和显存估计都对上了。")


if __name__ == "__main__":
    main()
