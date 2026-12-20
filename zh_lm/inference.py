"""给个开头，让模型接着写。换成 --method score 就只给原文打分。"""
import argparse
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from . import contrast
from .model import CONFIGS, build_model

NAME = "我们的模型"
ASSETS = Path(__file__).resolve().parents[1] / "assets"
WEIGHTS = ASSETS / "M.pt"
TOKENIZER = ASSETS / "tokenizer.json"
IDENTITY = json.loads((CONFIGS / "weights.json").read_bytes())
WEIGHTS_SHA256 = IDENTITY["sha256"]
TOKENIZER_SHA256 = IDENTITY["tokenizer_sha256"]
METHODS = ("score", "greedy", "contrast")
MAX_NEW, MAX_TEXT = 128, 64


def _verify(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"{path.name} 的 SHA-256 和 configs/weights.json 里记的不同。")


@lru_cache(maxsize=1)
def load(weights=WEIGHTS, tokenizer=TOKENIZER, *, local=False):
    weights, tokenizer = Path(weights), Path(tokenizer)
    # 换自己的 checkpoint 也得核对 Tokenizer。词表一样大，ID 100 也可能指向另一个词。
    _verify(tokenizer, TOKENIZER_SHA256)
    if not local:
        _verify(weights, WEIGHTS_SHA256)
    tok = Tokenizer.from_file(str(tokenizer))
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
    net = build_model().cpu().float().eval()
    net.load_state_dict(state["model"], strict=True)
    if sum(p.numel() for p in net.parameters()) != 100_092_672:
        raise ValueError("加载后数到的参数量和训练时的 100,092,672 对不上。")
    return tok, net


def encode(tok, text):
    ids = tok.encode(text, add_special_tokens=False).ids
    if not 1 <= len(ids) <= 192:
        raise ValueError("分词后至少要有 1 个词元，最多 192 个。")
    if not all(7 <= token < 32000 for token in ids):
        raise ValueError("开头里混进了特殊词元。")
    if tok.decode(ids, skip_special_tokens=False) != text:
        raise ValueError("把分词结果解码回来，和输入的文字对不上。")
    return [1, *ids]


@torch.inference_mode()
def score(net, ids, text):
    """BOS 给第一个 token 提供上下文。只给原文打分，末尾不算 EOS。"""
    start = perf_counter()
    tokens = torch.tensor([ids], dtype=torch.long)
    logits = net(tokens[:, :-1])
    losses = F.cross_entropy(logits[0], tokens[0, 1:], reduction="none")
    nll = losses.double().sum().item()
    if not math.isfinite(nll):
        raise RuntimeError("算出的原文损失是 NaN 或无穷大。")
    # “中文”可能切成不同数量的 token，但用 UTF-8 编码都是 6 个字节。
    # 和别的模型比较时，按字节算 BPB 才能用同一个分母。
    size = len(text.encode("utf-8"))
    return dict(model=NAME, bpb=nll / (math.log(2) * size), nll=nll,
                size=size, tokens=len(ids) - 1, seconds=round(perf_counter() - start, 6))


@torch.inference_mode()
def greedy(tok, net, ids, debug=None):
    start = perf_counter()
    c = net.cfg
    capacity = len(ids) + MAX_NEW
    if capacity > c.max_seq_len:
        raise ValueError("开头加上准备续写的部分，已经放不进上下文了。")
    weight = net.embed.weight
    kv = weight.new_empty((c.n_layers, 2, c.n_kv_heads, capacity, c.head_dim))
    used, generated, text = 0, [], ""
    context = ids
    for _ in range(MAX_NEW):
        states = contrast._states(net, torch.tensor([context], dtype=torch.long), kv, used)
        used += len(context)
        scores = F.linear(states[-1:], weight)[0]
        if not torch.isfinite(scores).all():
            raise RuntimeError("模型算出的 logits 里有 NaN 或无穷大。")
        scores[contrast.DROP] = -torch.inf
        token = int(scores.argmax())
        if token == 2:
            break
        generated.append(token)
        context = [token]
        text = tok.decode(generated, skip_special_tokens=False)
        # 一个汉字可能分成几个 token。字节没收齐时，末尾的替代字符先不算进字数。
        if len(text.rstrip("\ufffd")) >= MAX_TEXT:
            break
    if debug is not None:
        debug["ids"] = generated
    return dict(model=NAME, text=text[:MAX_TEXT], tokens=len(generated),
                seconds=round(perf_counter() - start, 6))


def validate_prompt(prompt):
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 160:
        raise ValueError("输入不能为空，最多 160 个字符。")
    if any(0xD800 <= ord(c) <= 0xDFFF or (ord(c) < 32 and c not in "\t\r\n") for c in prompt):
        raise ValueError("输入里有控制字符或无效的 Unicode 字符。")


def predict(prompt, method="contrast", *, weights=WEIGHTS, tokenizer=TOKENIZER, debug=None, local=False):
    if method not in METHODS:
        raise ValueError("--method 只支持 score、greedy 和 contrast。")
    validate_prompt(prompt)
    tok, net = load(weights, tokenizer, local=local)
    ids = encode(tok, prompt)
    if method == "score":
        result = score(net, ids, prompt)
    elif method == "greedy":
        result = greedy(tok, net, ids, debug)
    else:
        result = contrast.generate(torch, tok, net, ids, NAME, max_new=MAX_NEW,
                                   max_text=MAX_TEXT, debug=debug)
    if local:
        result["model"] = "本地检查点"
    return dict(**result, method=method, prompt_tokens=len(ids) - 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--weights", type=Path, default=WEIGHTS, help="评测用的权重，默认 assets/M.pt")
    group.add_argument("--local-checkpoint", type=Path, help="用自己保存的训练断点")
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER, help="分词器路径，默认读 assets/tokenizer.json")
    parser.add_argument("--method", choices=METHODS, default="contrast",
                        help="默认用 contrast 续写，greedy 每步选概率最高的词元，score 给原文打分")
    parser.add_argument("--text", required=True, help="要续写的开头或打分的原文，最多 160 字")
    args = parser.parse_args()
    try:
        result = predict(args.text, args.method, weights=args.local_checkpoint or args.weights,
                         tokenizer=args.tokenizer, local=args.local_checkpoint is not None)
    except FileNotFoundError as exc:
        parser.error(f"找不到 {exc.filename}。权重和分词器默认从 assets/ 读取，也可以用 --weights 和 --tokenizer 指定路径。")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
