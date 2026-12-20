"""复算本轮计时，核对保存的逐条精度记录。加 --interval 可用 NumPy 复算区间。"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median, quantiles

HERE = Path(__file__).resolve().parent
ENGINES = {
    "fixed": ("llama", "ours", "transformers"),
    "greedy": ("llama", "ours", "lookup", "llama_lookup"),
    "text": ("base", "contrast", "greedy", "lookup"),
    "holdout": ("llama", "ours", "lookup"),
}
SIZES = {"fixed": 36, "greedy": 192, "text": 192, "holdout": 32}


def check(ok, where):
    if not ok:
        raise ValueError(f"核对失败，{where}")


def read_timings(holdout):
    # 两组 192 条输入打乱的顺序不同。只在同一任务的同一行内配对。
    tables = {task: [{} for _ in range(n)] for task, n in SIZES.items() if task != "holdout"}
    inputs = {task: {} for task in tables}
    with (HERE / "paired.csv").open(encoding="utf8", newline="") as f:
        reader = csv.reader(f)
        check(next(reader) == ["task", "row", "input", "order", "engine", "ms"], "CSV 表头")
        for task, index, key, order, engine, ms in reader:
            i = int(index)
            where = f"{task} 第 {i} 行 {engine}"
            check(0 <= i < SIZES[task] and inputs[task].setdefault(i, key) == key, where)
            row = tables[task][i]
            check(engine not in row and int(order) == len(row), where)
            row[engine] = float(ms)
    check(inputs["fixed"] == {i: str(i) for i in range(36)}, "固定输入轮次")
    expected = {f"{source}-{i}" for source in ("test", "extra") for i in range(96)}
    check(set(inputs["greedy"].values()) == set(inputs["text"].values()) == expected, "输入集合")

    tables["holdout"] = [r["ms"] for r in holdout]
    for task, rows in tables.items():
        engines = ENGINES[task]
        check(len(rows) == SIZES[task], task)
        for i, row in enumerate(rows):
            check(row.keys() == set(engines) and all(isfinite(v) and v > 0 for v in row.values()),
                  f"{task} 第 {i} 行计时")
        # 32 段补测分给三个引擎，每个顺位最多差一次。
        for order in zip(*rows):
            counts = Counter(order).values()
            check(len(counts) == len(engines) and max(counts) - min(counts) <= 1, f"{task} 运行顺序")
    return tables


def bootstrap(ratios):
    import numpy as np

    draws = np.random.default_rng(5070).integers(len(ratios), size=(10000, len(ratios)))
    return np.quantile(np.median(np.array(ratios)[draws], axis=1), [0.025, 0.975])


def report(task, rows, summary, interval):
    print(f"\n{task} 共 {len(rows)} 组，耗时单位为 ms")
    for engine in ENGINES[task]:
        times = [r[engine] for r in rows]
        p50 = median(times)
        p95 = quantiles(times, n=20, method="inclusive")[-1]
        a, b = summary["ms_p50_p95"][engine]
        check(isclose(p50, a) and isclose(p95, b), f"{task} {engine} 分位数")
        print(f"  {engine:14} P50 {p50:7.3f}   P95 {p95:7.3f}")
    for pair, expected in summary["pairs"].items():
        before, after = pair.split("/")
        ratios = [r[before] / r[after] for r in rows]
        ratio = median(ratios)
        wins = sum(x > 1 for x in ratios)
        check(isclose(ratio, expected["ratio"]) and wins == expected["wins"]
              and len(rows) == expected["n"], f"{task} {pair} 配对")
        line = f"  {pair:20} {ratio:.3f} 倍，后者更快 {wins}/{len(rows)}"
        if interval:
            lo, hi = bootstrap(ratios)
            a, b = expected["interval"]
            check(isclose(lo, a) and isclose(hi, b), f"{task} {pair} 区间")
            line += f"，95% 区间 [{lo:.3f}, {hi:.3f}]"
        print(line)


def check_logits(task, row, steps, index):
    errors = row["max_abs"]
    check(row["passed"] and row["positions"] == steps + 1 and row["top1_mismatch"] == 0
          and errors.keys() == set(ENGINES[task]) and all(0 <= x <= 0.001 for x in errors.values()),
          f"{task} 第 {index} 行 logits")
    return max(errors.values())


def check_accuracy(data):
    fixed = data["fixed"]
    check(set(fixed) == {"initial", "post", "mutate_0", "mutate_1", "mutate_2"}, "固定输入检查")
    err = max(check_logits("fixed", r, 32, k) for k, r in fixed.items())
    print(f"\n固定输入计时前后及换回检查都通过，最大绝对误差 {err:.8f}")

    for task, steps in (("greedy", 32), ("holdout", 64)):
        rows = data[task]
        errors = []
        for i, r in enumerate(rows):
            check(r["same"] and r["done"] == steps, f"{task} 第 {i} 行输出")
            errors.append(check_logits(task, r, steps, i))
            groups = r["groups"]
            check(len(groups) == 3 and all(type(x) is int and x >= 0 for x in groups)
                  and sum((k + 1) * x for k, x in enumerate(groups)) <= steps, f"{task} 第 {i} 行提议数")
            if task == "greedy":
                check(groups == r["llama_groups"], f"第 {i} 行 Lookup 接受数")
        print(f"{task} 共 {steps * len(rows)} 个 token 一致，每路检查 {(steps + 1) * len(rows)} 个位置，"
              f"最大绝对误差 {max(errors):.8f}")
    lengths = [r["prefix"] for r in data["greedy"]]
    check((min(lengths), max(lengths)) == (30, 54), "Greedy 长度")
    check(Counter(r["prefix"] for r in data["holdout"]) == {24: 8, 64: 8, 112: 8, 176: 8}, "补测长度")
    a, b, c = map(sum, zip(*(r["groups"] for r in data["greedy"])))
    check((a, b, c) == (961, 245, 787), "Lookup 提议总数")
    print(f"Lookup 共 {a+b+c} 组，额外接受 0、1、2 个的分别有 {a}、{b}、{c} 组，少调用 {b+2*c} 次")

    for task, n in (("text", 192), ("edge", 17)):
        rows = data[task]
        check(len(rows) == n, task)
        for i, r in enumerate(rows):
            check(r["greedy"] and r["passed"] and r["same"] and 1 <= r["decisions"] <= 128
                  and r["candidate_mismatch"] == r["winner_mismatch"] == 0
                  and 0 <= r["max_abs"] <= 0.001 and 0 <= r["max_score_error"] < float("inf"),
                  f"{task} 第 {i} 行候选与赢家")
            if task == "text":
                check(r["contrast"] and r["full_greedy"] and r["decisions"] - r["tokens"] in (0, 1),
                      f"第 {i} 行文字输出")
        print(f"{task} 通过 {n}/{n} 条，三候选 logits 最大绝对误差 {max(r['max_abs'] for r in rows):.8f}")
    decisions = sum(r["decisions"] for r in data["text"])
    tokens = sum(r["tokens"] for r in data["text"])
    check((decisions, tokens, data["ties"], data["invalid"]) == (7859, 7845, 0, 12), "入口统计")
    print(f"三候选 {decisions} 次决策，正文 {tokens} 个 token，EOS {decisions-tokens} 次，拒绝无效输入 12 次")


def check_auto():
    # Auto 另跑了一轮，不能拿这一轮的 llama.cpp 时间除以上一轮的时间。
    pairs = defaultdict(dict)
    errors = []
    with (HERE / "stages.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["stage"] != "match_auto" or r["path"] not in ("ours", "llama"):
                continue
            i, engine = int(r["pair"]), r["path"]
            value = float(r["total_ms"])
            check(engine not in pairs[i] and 0 < value < float("inf"), "Auto 计时")
            pairs[i][engine] = value
            if engine == "llama":
                errors.append(float(r["max_abs"]))
    check(set(pairs) == set(range(192)) and all(len(r) == 2 for r in pairs.values()), "Auto 配对")
    ours, llama = [median(r[k] for r in pairs.values()) for k in ("ours", "llama")]
    ratio = median(r["llama"] / r["ours"] for r in pairs.values())
    print(f"Flash Attention Auto 同轮逐步解码，本文 {ours:.2f} ms，llama.cpp {llama:.2f} ms，"
          f"配对加速中位数 {ratio:.3f} 倍，llama.cpp 最大绝对误差 {max(errors):.5f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval", action="store_true", help="用 NumPy 做 10,000 次配对重采样")
    args = parser.parse_args()
    data = json.loads((HERE / "checks.json").read_bytes())
    check(hashlib.sha256((HERE / "paired.csv").read_bytes()).hexdigest() == data["paired_sha256"],
          "paired.csv 文件摘要")
    for name in ("greedy", "text", "edge", "holdout"):
        columns, *rows = data[name]
        data[name] = [dict(zip(columns, row, strict=True)) for row in rows]
    tables = read_timings(data["holdout"])
    for task, rows in tables.items():
        report(task, rows, data["summary"][task], args.interval)
    check_accuracy(data)
    check_auto()
    print("计时和精度记录核对通过。")


if __name__ == "__main__":
    main()
