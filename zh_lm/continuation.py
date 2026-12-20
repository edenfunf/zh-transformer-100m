"""从初训断点接着跑 768 步，取最后 500 步的平均权重。"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from .data import BOS, EOS, IGNORE, load_streams
from .model import build_model
from .train import CFG, optimizer, require_gpu, restore, save_checkpoint, update

STEPS, START, SEED = 768, 269, 743003
ROWS = 2048
RATE = 3e-5


def blocks_from_streams(directory):
    sources = load_streams(directory)
    n = ROWS * CFG["seq"] + 1
    if min(map(len, sources)) < n:
        raise ValueError(f"有一路数据不够，续训每路至少要 {n:,} 个词元")
    # 这里的 513 个 token 必须连续。筛掉中间一行，再拼前后两行，就会造出原文没有的相邻词。
    # 已经按行筛选过的语料用 --rows 读，保留每行原本的最后一个标签。
    return np.stack([np.lib.stride_tricks.sliding_window_view(x[:n], 513)[::512]
                     for x in sources])


def arrange(rows, seed=SEED):
    if rows.shape != (3, ROWS, 513) or rows.dtype != np.dtype("<u2"):
        raise ValueError("续训要三组数据，每组 2048 行、每行 513 个词元，按小端 uint16 存")
    if rows.max() >= 32000 or not np.array_equal(rows[:, :, :-1] == EOS, rows[:, :, 1:] == BOS):
        raise ValueError("词元编号超过了 31999，或者这一行里的 EOS 和 BOS 没有成对出现")
    rng = np.random.default_rng(seed)
    # 分开洗牌，换 seed 只改变顺序。每份语料仍占 2,048 行，交替出现。
    orders = np.stack([rng.permutation(ROWS) for _ in range(3)], axis=1)
    return rows[np.arange(3), orders].reshape(STEPS, 8, 513)


class WeightAverage:
    def __init__(self):
        self.sums = {}
        self.count = 0

    @torch.no_grad()
    def add(self, net):
        for name, p in net.named_parameters():
            if self.count == 0:
                # 重跑第二种顺序（seed 743021）时，FP32 逐步平均在末层 RMSNorm 上的误差超过了 2e-5。
                # 改用 FP64 累加，最后才取平均、转回 FP32。复查同一批参数，最大误差从 2.19e-5 降到 2.37e-7。
                self.sums[name] = p.to(torch.float64, copy=True)
            else:
                self.sums[name].add_(p)
        self.count += 1

    @torch.no_grad()
    def apply(self, net):
        if not self.count:
            raise ValueError("还没存过一份权重，没法取平均")
        for name, p in net.named_parameters():
            p.copy_(self.sums[name] / self.count)


def continue_training(parent, rows, output, seed):
    require_gpu()
    if output.exists() or output.suffix != ".pt":
        raise ValueError("输出文件要以 .pt 结尾，不能覆盖已有文件")
    batches = arrange(rows, seed)
    state = torch.load(parent, weights_only=True, map_location="cpu", mmap=True)
    net = build_model().cuda().train()
    opt = optimizer(net)
    step, targets = restore(net, opt, state)
    del state
    avg = WeightAverage()
    extra = 0
    for i, batch in enumerate(batches, 1):
        ids = batch.astype(np.int64)
        y = ids[:, 1:].copy()
        y[y == BOS] = IGNORE
        n = int((y != IGNORE).sum())
        pair = torch.from_numpy(np.stack([ids[:, :-1], y])).unbind(0)
        stats = update(net, opt, pair, n, RATE, isolate=True)
        extra += n
        # 第 269 步更新后才取第一份。提前到更新前，整个平均窗口都会往前错一步。
        if i >= START:
            avg.add(net)
        if i % 64 == 0:
            print(f"续训第 {i} 步  已预测 {extra} 次  这一步的损失 {stats[0].item():.5f}")
    if avg.count != 500:
        raise RuntimeError("末尾应该正好取到 500 份权重，实际数量对不上")
    # 中途写回平均值会改变下一步的梯度，末步权重和平均权重就没法在同一次训练里比较了。
    avg.apply(net)
    save_checkpoint(output, dict(model=net.state_dict(), train_tokens=targets + extra,
                               updates=step + STEPS, average=[START, STEPS], seed=seed,
                               rows_sha256=hashlib.sha256(rows.tobytes()).hexdigest()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True, help="初训存的断点，里面要有 AdamW 状态")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path, help="续训用的三个 .bin 文件放在哪个目录")
    source.add_argument("--rows", type=Path, help="筛好行的 .npy 文件，形状 [3, 2048, 513]")
    args = parser.parse_args()
    rows = (np.load(args.rows, allow_pickle=False) if args.rows else blocks_from_streams(args.data))
    continue_training(args.parent, rows, args.output, args.seed)


if __name__ == "__main__":
    main()
