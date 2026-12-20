"""从头训练，或者用 --resume 接着跑。--smoke 在 CPU 上只跑一步。"""
import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import Corpus, load_streams
from .model import CONFIGS, Config, Transformer, build_model

CFG = json.loads((CONFIGS / "train.json").read_bytes())


def learning_rate(step, targets):
    warm = CFG["warmup_steps"]
    peak = CFG["peak_lr"]
    if step <= warm:
        return peak * step / warm
    # warmup 按步数算，之后的 cosine decay 按有效标签数算。
    # 跳过 BOS 后，预热结束时可能还没攒够 start 个标签，进度从 0 起算。
    start = warm * CFG["batch"] * CFG["seq"]
    fraction = (targets - start) / (CFG["first_budget"] - start)
    progress = min(1.0, max(0.0, fraction))
    floor = CFG["lr_floor_ratio"]
    return peak * (floor + (1 - floor) * (1 + math.cos(math.pi * progress)) / 2)


def optimizer(net):
    return torch.optim.AdamW(
        net.parameters(), lr=CFG["peak_lr"], betas=tuple(CFG["betas"]),
        eps=CFG["eps"], weight_decay=CFG["weight_decay"],
        fused=net.embed.weight.is_cuda,
    )


def update(net, opt, batch, count, lr, *, isolate=False):
    device = net.embed.weight.device
    x, y = (item.to(device) for item in batch)
    if count <= 0:
        raise ValueError("这一批没有能算损失的标签")
    opt.param_groups[0]["lr"] = lr
    opt.zero_grad(set_to_none=True)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = net(x, isolate=isolate)
        # 第一批有 9 个 BOS 不计入 loss，分母是 4,087。
        # 复现旧权重时，我在这里多调了一次 logits.float()，第一批的 loss 就变了。
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(),
                               ignore_index=-100, reduction="sum") / count
    loss.backward()
    # 日志里的 5.4 是裁剪前的范数。clip_grad_norm_ 返回的正是这个值。
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), CFG["clip"], error_if_nonfinite=True)
    opt.step()
    return torch.stack((loss.detach(), norm.detach()))


def save_checkpoint(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    # 写到一半磁盘满了，也要能从上一个完整断点恢复。
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temp)
    os.replace(temp, path)


def checkpoint(net, opt, corpus, step, targets):
    return dict(model=net.state_dict(), optimizer=opt.state_dict(), updates=step,
                train_tokens=targets, data_sha256=corpus.fingerprint(step),
                recipe=CFG, architecture=asdict(net.cfg), cpu_rng=torch.get_rng_state(),
                gpu_rng=torch.cuda.get_rng_state() if net.embed.weight.is_cuda else None)


def check_adam_state(net, saved, step):
    # 这里只有一个参数组，顺序和 net.parameters() 一样。少一条记录时，
    # AdamW 会给那个参数重新建状态，单看剩下的步数发现不了。
    if not isinstance(saved, dict):
        raise ValueError("断点里没有 AdamW 状态")
    params = list(net.named_parameters())
    groups = saved.get("param_groups", [])
    ids = groups[0].get("params", []) if len(groups) == 1 else []
    if len(ids) != len(params) or len(set(ids)) != len(ids):
        raise ValueError("AdamW 参数组和模型对不上")
    states = saved.get("state")
    if not isinstance(states, dict):
        raise ValueError("断点里没有 AdamW 状态")
    if step == 0 and not states:
        return  # 第一次更新后才会有一阶矩和二阶矩。
    for param_id, (name, param) in zip(ids, params, strict=True):
        entry = states.get(param_id)
        if not isinstance(entry, dict) or not entry:
            raise ValueError(f"AdamW 缺少 {name} 的状态")
        counter = entry.get("step")
        if not torch.is_tensor(counter) or counter.ndim != 0 or counter.item() != step:
            raise ValueError(f"AdamW 里 {name} 的步数和断点第 {step} 步对不上")
        for key in ("exp_avg", "exp_avg_sq"):
            moment = entry.get(key)
            if not torch.is_tensor(moment) or moment.shape != param.shape:
                raise ValueError(f"AdamW 里 {name} 的 {key} 缺失或形状不对")
    if len(states) != len(params):
        raise ValueError("AdamW 里多出了模型用不到的状态")


def restore(net, opt, state, corpus=None):
    if state.get("recipe") != CFG or state.get("architecture") != asdict(net.cfg):
        raise ValueError("断点里的配置和当前模型或训练参数对不上")
    step = state["updates"]
    # --resume 要从原位置继续读。换新语料做续训时，只恢复训练状态。
    if corpus is not None and state["data_sha256"] != corpus.fingerprint(step):
        raise ValueError("断点之前读过的语料前缀变了，没法从原位置接着跑")
    if (state["gpu_rng"] is not None) != net.embed.weight.is_cuda:
        raise ValueError("保存断点和恢复时的设备类型不同，一边用了 GPU，另一边用了 CPU")
    check_adam_state(net, state.get("optimizer"), step)
    net.load_state_dict(state["model"], strict=True)
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["cpu_rng"])
    if state["gpu_rng"] is not None:
        torch.cuda.set_rng_state(state["gpu_rng"])
    return step, state["train_tokens"]


def require_gpu():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("训练要用支持 BF16 的 CUDA 显卡。在 CPU 上试一步用 --smoke。")
    torch.backends.cuda.matmul.allow_tf32 = False


def train(directory, path, resume, stop_after):
    require_gpu()
    if resume != path.is_file():
        raise ValueError("接着跑需要已有的断点，从头训练要用新的文件名")
    corpus = Corpus(load_streams(directory), CFG["batch"], CFG["seq"])
    torch.manual_seed(CFG["seed"])
    net = build_model().cuda().train()
    opt = optimizer(net)
    step = targets = 0
    if resume:
        state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        step, targets = restore(net, opt, state, corpus)
        del state
    # --stop-after 只决定这次在哪儿停。拿它算衰减，分几次跑就会提前降到最低学习率。
    stop = min(corpus.capacity, stop_after if stop_after is not None else corpus.capacity)
    if step >= stop or targets >= CFG["first_budget"]:
        raise ValueError("没有下一步可跑了。可能是语料用完了，也可能已经到了设定的步数或训练量")
    window = []
    while step < stop and targets < CFG["first_budget"]:
        batch, count = corpus.batch(step, CFG["first_budget"] - targets)
        step += 1
        targets += count
        lr = learning_rate(step, targets)
        window.append(update(net, opt, batch, count, lr))
        done = step == stop or targets == CFG["first_budget"]
        if step % 100 == 0 or done:
            loss, norm = torch.stack(window).mean(0).tolist()
            print(f"第 {step} 步  已预测 {targets} 次  平均损失 {loss:.5f}  平均梯度范数（裁剪前） {norm:.4f}  学习率 {lr:.6g}")
            window.clear()
        if done or step % CFG["checkpoint_every"] == 0:
            save_checkpoint(path, checkpoint(net, opt, corpus, step, targets))
    print("训练量已跑满，断点已保存" if targets == CFG["first_budget"] else "先停在这一步，之后用 --resume 接着跑")


def smoke():
    torch.set_num_threads(1)
    torch.manual_seed(CFG["seed"])
    texts = ("傍晚的风吹过河面。", "水遇冷会凝结成冰。", "今天图书馆开放。")
    vocab = {ch: i + 7 for i, ch in enumerate(sorted(set("".join(texts))))}
    streams = [np.array([1, *(vocab[ch] for ch in s), 2] * 24, dtype="<u2") for s in texts]
    corpus = Corpus(streams, batch=3, seq=16)
    net = Transformer(Config(2, 32, 64, 4, 2, len(vocab) + 7, 16))
    opt = optimizer(net)
    batch, count = corpus.batch(0, 48)
    print("用三句话跑一步，每个字单独编号。")
    print("第一行输入", batch[0][0].tolist())
    print("对应的标签", batch[1][0].tolist())
    with torch.no_grad():
        print("嵌入后", tuple(net.embed(batch[0]).shape), "logits 的形状", tuple(net(batch[0]).shape))
    before = net.embed.weight.detach().clone()
    stats = update(net, opt, batch, count, CFG["peak_lr"])
    change = (net.embed.weight.detach() - before).abs().max().item()
    if not torch.isfinite(stats).all() or not change > 0:
        raise RuntimeError("这一步的损失或梯度不是有限数，或者嵌入权重没有变化")
    print(f"算入损失的标签 {count} 个  交叉熵 {stats[0]:.5f}  梯度范数（裁剪前） {stats[1]:.5f}  嵌入权重最大改变量 {change:.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--smoke", action="store_true")
    source.add_argument("--data", type=Path, help="mini.bin、edu.bin 和 sky.bin 所在的目录")
    parser.add_argument("--output", type=Path, help="训练断点存到哪个 .pt 文件")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int, help="累计跑到第几步就存盘暂停")
    args = parser.parse_args()
    if args.smoke:
        if args.output or args.resume or args.stop_after is not None:
            parser.error("--smoke 只在 CPU 上试一步，不读写断点，单独使用就行")
        smoke()
    else:
        if args.output is None or args.output.suffix != ".pt":
            parser.error("训练断点要用 --output 指定，文件名以 .pt 结尾")
        train(args.data, args.output, args.resume, args.stop_after)


if __name__ == "__main__":
    main()
