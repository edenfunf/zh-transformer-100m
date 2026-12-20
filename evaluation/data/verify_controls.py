"""从匿名逐题分数复算 C³ 去文、换文和续写对照。"""
from collections import defaultdict

import numpy as np

from verify import check, rows


def passage_pairs(seed, records, original):
    pairs = defaultdict(list)
    seen = set()
    for r in records:
        index = r["index"]
        check(index in original and index not in seen, "换文对照的题号不在主表里或重复了")
        seen.add(index)
        ref = original[index]
        r["article"] = ref["cluster"]
        for name in ("SWA", "Yumiao"):
            check(float(r[name + "_original"]) == float(ref[name]), "原文重测与主表不一致")
            check(0 <= float(r[name + "_replaced"]) <= 1, "换文得分超出范围")
        pairs[r["pair"]].append(r)

    articles = set()
    blocks = []
    for group in pairs.values():
        docs = {r["article"] for r in group}
        check(len(docs) == 2 and not (docs & articles), "文章没有两两配对")
        articles.update(docs)
        check(len({(r["subset"], r["passage_tokens"]) for r in group}) == 1, "类别或长度不同")
        totals = [sum(float(r[name + mode]) for r in group)
                  for name in ("SWA", "Yumiao") for mode in ("_original", "_replaced")]
        blocks.append([len(group), *totals])

    data = np.array(blocks)
    print(f"C³ 配对种子 {seed}，共 {len(seen):,} 题、{len(blocks):,} 对文章")
    n, a, b, c, d = data.T
    units = np.column_stack((n, (a-b)-(c-d)))
    for name, name_key, i in (("我们的模型", "SWA", 1), ("Yumiao Base", "Yumiao", 3)):
        full, swap = data[:, i:i+2].sum(axis=0)
        print(f"{name}  原文 {full:g}，换文 {swap:g}，原文净增 {100*(full-swap)/len(seen):.2f} 个百分点")

        gain = [float(r[name_key + "_original"]) - float(r[name_key + "_replaced"]) for r in records]
        print("由错变对", gain.count(1), "由对变错", gain.count(-1))
    print(f"净增差（我们减去 Yumiao）{100*units[:, 1].sum()/len(seen):+.2f} 个百分点")
    if seed != 20261220:
        return seen
    # 两篇互换过文章，同一篇也可能带几道题。抽样时把这一对的所有题一起带上。
    rng = np.random.default_rng(20261220)
    draws = []
    for _ in range(100):
        sample = rng.integers(len(units), size=(200, len(units)))
        sizes, diff = units[sample].sum(axis=1).T
        draws.extend(100*diff/sizes)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    print(f"净增差的 95% 区间 [{lo:+.2f}, {hi:+.2f}]")
    return seen


def reading():
    original = {r["index"]: r for r in rows("observations.csv") if r["metric"] == "c3_token"}
    removed = list(rows("c3-removed.csv"))
    check(len(removed) == len(original) == 3219 and {r["index"] for r in removed} == set(original),
          "去文对照和主表题号不一致")
    for name in ("SWA", "Yumiao"):
        before = sum(float(r[name + "_no_passage"]) for r in removed)
        after = sum(float(r[name]) for r in original.values())
        print(f"{name} 共 {len(removed):,} 题，仅问题和选项 {before:g}，带原文 {after:g}")

    records = defaultdict(list)
    for row in rows("c3-pairs.csv"):
        records[int(row["seed"])].append(row)
    check(set(records) == {20261220, 20261221, 20261222}, "配对种子和原记录不符")
    samples = [passage_pairs(seed, group, original) for seed, group in sorted(records.items())]
    check(samples[0] == samples[1] == samples[2], "更换配对时题目变了")


def question_pairs():
    main = {r["index"]: r for r in rows("observations.csv") if r["metric"] == "c3_token"}
    by_pair = defaultdict(list)
    articles = set()
    for r in rows("c3-questions.csv"):
        item = main[r["index"]]
        check(item["cluster"] not in articles, "同一篇文章重复入选")
        articles.add(item["cluster"])
        for name in ("SWA", "Yumiao"):
            check(float(item[name]) == int(r[name + "_original"]), "原问得分和主表不符")
            for field in ("original", "other", "without", "changed"):
                check(r[name + "_" + field] in ("0", "1"), "得分或改选标记不对")
        by_pair[int(r["pair"])].append(r)
    check(len(by_pair) == 999 and all(len(p) == 2 for p in by_pair.values()), "题目没有两两配对")
    gains = []
    for name in ("SWA", "Yumiao"):
        fields = ("original", "other", "without", "changed")
        obs = np.array([[int(r[name + "_" + f]) for f in fields]
                        for i in sorted(by_pair) for r in by_pair[i]])
        print(name, "原问、换问、去问、换问后改选", obs.sum(axis=0))
        gains.append((obs[:, 0] - obs[:, 1]).reshape(-1, 2).mean(axis=1))
    # 同一对问句互相替换。两边模型也要抽到同一对，才能直接估计增益之差。
    blocks = np.stack([*gains, gains[0] - gains[1]], axis=1)
    rng = np.random.default_rng(20261220)
    draws = np.concatenate([blocks[rng.integers(len(blocks), size=(200, len(blocks)))].mean(axis=1)
                            for _ in range(100)])
    for key, value, values in zip(("我们的模型", "Yumiao", "增益差"), blocks.mean(0), draws.T):
        low, high = np.percentile(values * 100, [2.5, 97.5])
        print(f"{key} {value*100:+.2f} 个百分点，95% 区间 [{low:+.2f}, {high:+.2f}]")


def paired_intervals(samples):
    # 保留每一类的 36 个开头。同一个开头下的两版续文一起抽，才能比较这一次改动。
    rng = np.random.default_rng(775027)
    comparisons = ("V1_contrast", "SWA_greedy")
    draws = np.zeros((20000, len(comparisons)))
    for domain in ("mini", "edu", "sky", "news"):
        group = [r for r in samples if r["domain"] == domain]
        check(len(group) == 36, "每类应该有 36 个开头")
        gains = np.array([[int(r["SWA_contrast"]) - int(r[k]) for k in comparisons] for r in group])
        draws += gains[rng.integers(36, size=(20000, 36))].sum(axis=1) * 100 / len(samples)
    for label, series in zip(("换权重", "换解码方式"), draws.T):
        lo, hi = np.percentile(series, [1.25, 98.75])
        print(f"{label}，通过率差值的 97.5% 区间 [{lo:+.2f}, {hi:+.2f}] 个百分点")


def check_votes(samples):
    # 先分别看两轮，再检查「两轮都过」这个判定能不能逐条还原。
    by_id = {r["id"]: r for r in samples}
    votes = defaultdict(dict)
    groups = {"SWA_greedy", "SWA_contrast", "V1_contrast", "Yumiao_contrast"}
    for row in rows("judge-votes.csv"):
        i, group = row["id"], row["group"]
        check(i in by_id and group in groups and i not in votes[group], "票号、组别或重复票")
        check(row["domain"] == by_id[i]["domain"], "两份记录的来源不同")
        a, b = int(row["round1"]), int(row["round2"])
        check(a in (0, 1) and b in (0, 1) and a * b == int(by_id[i][group]), "盲评判定不符")
        votes[group][i] = a, b
    for group in sorted(groups):
        check(votes[group].keys() == by_id.keys(), "缺少盲评记录")
        pairs = votes[group].values()
        first, second = map(sum, zip(*pairs))
        both = sum(a * b for a, b in pairs)
        agree = sum(a == b for a, b in pairs)
        print(f"{group} 两轮各通过 {first}、{second} 篇，都通过 {both} 篇，"
              f"至少一轮通过 {first+second-both} 篇，两轮一致 {agree}/{len(pairs)}")


def xwinograd():
    # 只排除局部重合的两题，保留选项相同的题，单看查重带来的变化。
    records = [r for r in rows("observations.csv") if r["metric"] == "xw"]
    check(sorted(int(r["index"]) for r in records) == list(range(504)), "XWinograd 题号")
    clean = [r for r in records if int(r["index"]) not in {454, 492}]
    for group in (records, clean):
        for model in ("SWA", "Yumiao"):
            hits = sum(float(r[model]) for r in group)
            print(f"XWinograd {model} {hits:g}/{len(group)} = {hits/len(group):.2%}")


def continuations():
    samples = list(rows("generation-pairs.csv"))
    check(len(samples) == len({r["id"] for r in samples}) == 144, "每个开头应该只出现一次")
    for r in samples:
        check((int(r["matched_chars"]) >= 32) == bool(r["greedy8_first32"]) == bool(r["contrast8_first32"]),
              "长度不足的续文不能参与前 32 字符的比较")
    check_votes(samples)
    news = [r for r in samples if r["domain"] == "news" and not int(r["SWA_contrast"])]
    print(f"新闻里没通过的 {len(news)} 篇中，{sum(1-int(r['contrast8']) for r in news)} 篇未检出连续 8 字重复")
    paired_intervals(samples)
    for size, suffix in ((0, ""), (32, "_first32")):
        used = [r for r in samples if int(r["matched_chars"]) >= size]
        a, b = (sum(int(r[k + suffix]) for r in used) for k in ("greedy8", "contrast8"))
        label = "两篇截齐" if not size else "只看前 32 个字符"
        print(f"{label}，检出重复片段的有 {a}/{len(used)} 和 {b}/{len(used)} 篇")
    clean = [r for r in samples if not int(r["contrast8"])]
    print(f"截齐后没检出重复的 {len(clean)} 篇中，原续文未获两票的有 {sum(1-int(r['SWA_contrast']) for r in clean)} 篇")


if __name__ == "__main__":
    reading()
    question_pairs()
    xwinograd()
    continuations()
