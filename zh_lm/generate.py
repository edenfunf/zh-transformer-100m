"""用最终权重在单卡上续写。重复传 --text 可以复用权重和 CUDA Graph。"""

import argparse
from copy import deepcopy
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import json

if __name__ == "__main__":
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"

import numpy as np
import torch
from . import inference as api
from .cuda_contrast import Decoder
from .engine import Contrast, Stream, Lookup, validate_model


def select(x):
    if not np.isfinite(x).all():
        raise RuntimeError("出现了无效分数")
    # 留着 EOS（2），跳过其它特殊 token。
    i = 7 + int(x[7:].argmax())
    return 2 if x[2] >= x[i] else i


class Generator:
    @torch.inference_mode()
    def __init__(self, tok, net, method="contrast"):
        if method not in ("contrast", "greedy", "lookup"):
            raise ValueError(method)
        validate_model(net)
        self.tok, self.net, self.method = tok, net, method
        self.buckets = (32, 48, 64, 128, 193)
        self.pool = {}
        if method == "contrast":
            self.decoder = Contrast(tok, net, self.buckets)

    def prepare(self, cap):
        if cap not in self.pool:
            if self.method == "lookup":
                self.pool[cap] = Lookup(self.net, cap)
            else:
                self.pool[cap] = Stream(self.net, cap)
        return self.pool[cap]

    @torch.inference_mode()
    def run(self, prompt):
        if self.method == "contrast":
            return self.decoder.run(prompt)
        Decoder._check_precision()
        api.validate_prompt(prompt)
        history = api.encode(self.tok, prompt)
        n = len(history)
        engine = self.prepare(next(c for c in self.buckets if n <= c))
        scores = engine.prefill(history)
        text = ""
        while len(history) - n < api.MAX_NEW:
            token = select(scores)
            if token == 2:
                break
            history.append(token)
            text = self.tok.decode(history[n:], skip_special_tokens=False)
            if (
                len(text.rstrip("\ufffd")) >= api.MAX_TEXT
                or len(history) - n >= api.MAX_NEW
            ):
                break
            proposal = (
                engine.draft(history)
                if self.method == "lookup" and len(history) - n + 2 <= api.MAX_NEW
                else None
            )
            if not proposal:
                scores = engine.one(token)
                continue
            rows = engine.verify(token, proposal)
            take = 1
            for j, guess in enumerate(proposal):
                if guess == 2 or guess != select(rows[j]):
                    break
                history.append(guess)
                take += 1
                text = self.tok.decode(history[n:], skip_special_tokens=False)
                if (
                    len(text.rstrip("\ufffd")) >= api.MAX_TEXT
                    or len(history) - n >= api.MAX_NEW
                ):
                    return text[: api.MAX_TEXT], history[n:]
            engine.commit(take)
            scores = rows[take - 1]
        return text[: api.MAX_TEXT], history[n:]


def compare(gen, reference, prompt, count):
    # 用同一个进程先跑完两边的编译和录图，再轮换先后顺序。
    expected = reference.run(prompt)
    if gen.run(prompt) != expected:
        raise RuntimeError("预热时两边选词就不一致。")
    pairs = []
    for i in range(count):
        pair = {}
        jobs = [("before", reference), ("after", gen)]
        for key, model in jobs if i % 2 == 0 else jobs[::-1]:
            torch.cuda.synchronize()
            t = perf_counter_ns()
            result = model.run(prompt)
            torch.cuda.synchronize()
            pair[key] = (perf_counter_ns() - t) / 1e6
            if result != expected:
                raise RuntimeError("计时期间的选词和预热时不一致。")
        pairs.append(pair)
    return {
        "method": gen.method,
        "reference": "cuda_contrast.both" if gen.method == "contrast" else "greedy",
        "text": expected[0],
        "tokens": len(expected[1]),
        "speedup": median(r["before"] / r["after"] for r in pairs),
        "pairs_ms": pairs,
    }


def main():
    assets = api.ASSETS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=assets)
    parser.add_argument(
        "--method", choices=("contrast", "greedy", "lookup"), default="contrast"
    )
    parser.add_argument("--text", action="append", required=True)
    parser.add_argument(
        "--pairs",
        type=int,
        default=0,
        help="三候选和原双核版对比，Lookup 和逐步 Greedy 对比",
    )
    args = parser.parse_args()
    if args.pairs < 0 or (args.method == "greedy" and args.pairs):
        parser.error("计时请选择 contrast 或 lookup，--pairs 需要正整数。")
    if not torch.cuda.is_available() or os.name != "nt":
        parser.error(
            "这条路径用 Windows CUDA 13。CPU 续写请运行 python -m zh_lm.inference。"
        )
    torch.backends.cuda.matmul.allow_tf32 = False
    tok, net = api.load(args.assets / "M.pt", args.assets / "tokenizer.json")
    gpu = deepcopy(net).cuda()
    gen = Generator(tok, gpu, args.method)
    if args.pairs:
        reference = (
            Decoder(tok, gpu, fusion="both")
            if args.method == "contrast"
            else Generator(tok, gpu, "greedy")
        )
    for prompt in args.text:
        if args.pairs:
            print(
                json.dumps(
                    compare(gen, reference, prompt, args.pairs), ensure_ascii=False
                )
            )
        else:
            text, _ = gen.run(prompt)
            print(prompt + text)


if __name__ == "__main__":
    main()
