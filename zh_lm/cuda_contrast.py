"""比较 Eager 和 CUDA Graph 的单条续写耗时。加 --fusion 时，两边都用 CUDA Graph。"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F

from . import contrast, inference


class Decoder:
    """同一个 Decoder 复用 KV cache 和 pos。并发跑两条请求会互相覆盖。"""

    @torch.inference_mode()
    def __init__(self, tok, net, *, fusion=None):
        w, c = net.embed.weight, net.cfg
        if not w.is_cuda or net.training or w.dtype != torch.float32:
            raise ValueError("请用 CUDA 上的 FP32 模型，先调用 eval()。")
        self._check_precision()
        self.tok, self.net = tok, net
        # 最后一步也要留够三个候选的位置，最多占 1 + 192 + 127 + 3 = 323 格。
        capacity = 1 + 192 + inference.MAX_NEW + contrast.K - 1
        if capacity > c.max_seq_len:
            raise ValueError("模型的上下文放不下这组缓存。")
        self.kv = w.new_zeros((c.n_layers, 2, c.n_kv_heads, capacity, c.head_dim))
        self.history = w.new_zeros((capacity, c.d_model))
        self.current = w.new_zeros((1, c.d_model))
        self.pos = torch.ones(1, device=w.device, dtype=torch.long)
        self.columns = torch.arange(capacity, device=w.device)
        self.offsets = self.columns[:contrast.K]
        self.drop = torch.tensor(contrast.DROP, device=w.device)
        self.graph = None
        self.kernels = None
        if fusion is not None:
            from .fusion import Kernels
            self.kernels = Kernels(net, fusion)

    @staticmethod
    def _check_precision():
        if torch.is_autocast_enabled("cuda") or torch.backends.cuda.matmul.allow_tf32:
            raise ValueError("这组对照固定用 FP32，请关掉自动混合精度和 TF32。")

    def _step(self):
        logits = F.linear(self.current, self.net.embed.weight)
        filtered = logits.index_fill(1, self.drop, -torch.inf)
        prob, candidates = filtered.softmax(-1).topk(contrast.K)
        # 回放时 Python 不会重跑。让图每次从同一块显存读 pos，
        # 提前转成 Python 整数就没法跟着解码进度更新了。
        slots = self.pos + self.offsets
        past = self.columns < self.pos
        allowed = past | (self.columns == slots[:, None])
        states = contrast._states(self.net, candidates, self.kv, 0, allowed,
                                  slots=slots, kernels=self.kernels)
        directions = F.normalize(states, dim=-1)
        sim = directions @ self.history.T
        # 如果和前文的相似度全是负数，用 0 填空位反而会让空位拿到最高分。
        penalty = sim.masked_fill(~past, -torch.inf).amax(dim=1)
        scores = .4 * prob[0] - .6 * penalty
        winner = scores.argmax().reshape(1)
        chosen = self.kv.index_select(3, self.pos + winner)
        self.kv.index_copy_(3, self.pos, chosen)
        self.history.index_copy_(0, self.pos, directions.index_select(0, winner))
        self.current.copy_(states.index_select(0, winner))
        self.pos.add_(1)
        ok = torch.isfinite(logits).all() & torch.isfinite(scores).all()
        token = torch.where(ok, candidates[0].index_select(0, winner), -1)
        return logits, candidates, winner, scores, token

    @torch.inference_mode()
    def capture(self):
        self._check_precision()
        if self.graph is not None:
            return
        device = self.current.device
        with torch.cuda.device(device):
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                self.pos.fill_(1)
                for _ in range(4):
                    self._step()
            side.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side):
                self.outputs = self._step()
            self.graph = graph

    @torch.inference_mode()
    def run(self, prompt, *, replay=True, trace=None):
        inference.validate_prompt(prompt)
        self._check_precision()
        ids = inference.encode(self.tok, prompt)
        if replay and self.graph is None:
            self.capture()
        # 每条输入长度不同，prefill 也只跑一次。这张图只录反复执行的 decode。
        self.kv.zero_()
        self.history.zero_()
        x = torch.tensor([ids], device=self.current.device)
        h = contrast._states(self.net, x, self.kv, 0)
        self.pos.fill_(len(ids))
        self.history[:len(ids)].copy_(F.normalize(h, dim=-1))
        self.current.copy_(h[-1:])
        text, generated = "", []
        for _ in range(inference.MAX_NEW):
            if replay:
                self.graph.replay()
                step = self.outputs
            else:
                step = self._step()
            if trace is not None:
                # 图回放会复用输出缓冲区。直接存引用，最后看到的就全是同一步。
                trace.append(tuple(t.clone() for t in step))
            token = step[-1].item()
            if token == 2:
                break
            if not 7 <= token < self.net.cfg.vocab_size:
                raise RuntimeError("分数不是有限数，或选到了无效词元。")
            generated.append(token)
            text = self.tok.decode(generated, skip_special_tokens=False)
            if len(text.rstrip("\ufffd")) >= inference.MAX_TEXT:
                break
        return text[:inference.MAX_TEXT], generated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=inference.WEIGHTS)
    parser.add_argument("--tokenizer", type=Path, default=inference.TOKENIZER)
    parser.add_argument("--text", required=True)
    parser.add_argument("--fusion", choices=("rope", "attention", "both"),
                        help="加上这个选项后，两边都用图回放，只换指定的 CUDA 核")
    parser.add_argument("--pairs", type=int, default=5, help="交替跑几对，默认 5 对")
    args = parser.parse_args()
    if args.pairs < 1 or not torch.cuda.is_available():
        parser.error("需要可用的 CUDA 显卡，配对次数至少为 1。")
    torch.backends.cuda.matmul.allow_tf32 = False
    tok, net = inference.load(args.weights, args.tokenizer)
    gpu = deepcopy(net).cuda()
    decoder = Decoder(tok, gpu)

    def timed(fn):
        torch.cuda.synchronize()
        start = perf_counter()
        result = fn()
        torch.cuda.synchronize()
        return 1000 * (perf_counter() - start), result

    if args.fusion:
        # 两个版本各用一份缓存和一张图。编译和建图单独计时，免得算进单条续写耗时。
        expected = decoder.run(args.text)
        setup, fused = timed(lambda: Decoder(tok, gpu, fusion=args.fusion))
        capture, _ = timed(fused.capture)
        if fused.run(args.text) != expected:
            raise RuntimeError("两条路径的选词不同。")
        labels = ("graph", args.fusion)
        paths = (decoder.run, fused.run)
        init = dict(fusion_setup_ms=setup, capture_ms=capture)
    else:
        decoder.run(args.text, replay=False)
        setup, _ = timed(decoder.capture)
        expected = decoder.run(args.text)
        labels = ("eager", "graph")
        paths = (lambda p: decoder.run(p, replay=False), decoder.run)
        init = dict(capture_ms=setup)
    pairs = []
    # 两边轮流先跑，避免把先后顺序带来的差异算成加速。
    for i in range(args.pairs):
        pair = {}
        for j in ((0, 1) if i % 2 == 0 else (1, 0)):
            elapsed, result = timed(lambda: paths[j](args.text))
            if result != expected:
                raise RuntimeError("两种执行方式的输出不同，请先检查选词。")
            pair[labels[j]] = elapsed
        pairs.append(pair)
    print(json.dumps(dict(model=inference.NAME, text=expected[0], tokens=len(expected[1]),
                          device=torch.cuda.get_device_name(), **init,
                          paired_speedup=median(p[labels[0]] / p[labels[1]] for p in pairs),
                          pairs_ms=pairs), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
