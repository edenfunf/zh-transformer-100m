"""最终 100M 模型的单请求 CUDA 路径。图里持有 KV 和输出缓冲区，同一实例不能并发复用。"""

import ctypes as C
import torch
from torch.nn import functional as F

from . import inference as api
from .cuda_contrast import Decoder
from .fusion import Kernels, _call, _compile


def validate_model(net):
    # 后面的 CUDA 核按固定宽度读 float4。换了模型就要重新检查尺寸、精度和对齐。
    Decoder._check_precision()
    c = net.cfg
    if (
        c.n_layers,
        c.d_model,
        c.d_ff,
        c.n_heads,
        c.n_kv_heads,
        c.vocab_size,
        c.eps,
    ) != (12, 768, 2048, 12, 4, 32000, 1e-6) or c.max_seq_len < 323:
        raise ValueError("这个实现只支持本项目的 100M 模型。")
    device = net.embed.weight.device
    if (
        net.training
        or device.type != "cuda"
        or device.index != torch.cuda.current_device()
    ):
        raise ValueError("请在当前 CUDA 设备上用 eval 模式运行模型。")
    for t in (*net.parameters(), net.cos, net.sin):
        if (
            t.device != device
            or t.dtype != torch.float32
            or not t.is_contiguous()
            or t.data_ptr() % 16 != 0
        ):
            raise ValueError("模型和 RoPE 表需要同卡、连续且 16 字节对齐的 FP32 存储。")


def capture(fn):
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            fn()
    side.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        fn()
    return graph


def launch(name, grid, threads, *args):
    device = torch.cuda.current_device()
    driver, _, functions = _compile(device, "fast.cu")
    values = []
    for arg in args:
        if isinstance(arg, int):
            values.append(C.c_int(arg))
        else:
            if not arg.is_contiguous() or not arg.is_cuda or arg.device.index != device:
                raise ValueError(f"{name} 需要当前显卡上的连续张量。")
            values.append(C.c_void_p(arg.data_ptr()))
    params = (C.c_void_p * len(values))(*(C.addressof(v) for v in values))
    gx, gy = grid if isinstance(grid, tuple) else (grid, 1)
    stream = C.c_void_p(torch.cuda.current_stream().cuda_stream)
    _call(
        driver.cuLaunchKernel,
        functions[name],
        gx,
        gy,
        1,
        threads,
        1,
        1,
        0,
        stream,
        params,
        None,
    )


# 分别测过 QKV、Attention 输出、gate/up、down 和词表投影。
# 键是权重的形状，值是每行用几个 warp、每个 block 有几个线程。
GEOMETRY = {
    1: {
        (1280, 768): (2, 128),
        (768, 768): (4, 128),
        (4096, 768): (2, 128),
        (768, 2048): (4, 256),
        (32000, 768): (1, 64),
    },
    3: {
        (1280, 768): (4, 256),
        (768, 768): (4, 256),
        (4096, 768): (4, 128),
        (768, 2048): (4, 128),
        (32000, 768): (1, 64),
    },
}


def project(x, weight):
    m, d = weight.shape
    n = x.numel() // d
    if (
        x.shape[-1] != d
        or n not in GEOMETRY
        or (m, d) not in GEOMETRY[n]
        or x.dtype != torch.float32
        or weight.dtype != torch.float32
        or x.data_ptr() % 16
        or weight.data_ptr() % 16
    ):
        raise ValueError("投影输入不符合单行或三行 FP32 核的要求。")
    warps, threads = GEOMETRY[n][m, d]
    y = x.new_empty((*x.shape[:-1], m))
    launch(
        f"mv_{d}_{n}_{warps}", m // (threads // (32 * warps)), threads, x, weight, y, m
    )
    return y


def residual(h, add, norm):
    # 保留未归一化的残差给下一次加法，另写一个张量给下一层。
    y = torch.empty_like(h)
    launch("residual", h.numel() // 768, 256, h, add, norm.weight, y)
    return y


def block_tail(net, i, h, attention, linear):
    b = net.blocks[i]
    y = residual(h, linear(attention, b.attn.out.weight), b.ff_norm)
    z = linear(y, b.gate_up.weight)
    mid = z.new_empty((*h.shape[:-1], 2048))
    launch("activation", mid.numel() // 256, 256, z, mid)
    nxt = net.blocks[i + 1].attn_norm if i + 1 < len(net.blocks) else net.norm
    return residual(h, linear(mid, b.down.weight), nxt)


def prefill_states(net, ids, kv):
    n = ids.shape[1]
    h = net.embed(ids)
    y = net.blocks[0].attn_norm(h)
    for i, b in enumerate(net.blocks):
        z = b.attn.qkv(y)
        q = z.new_empty(1, n, 12, 64)
        k, v = [z.new_empty(1, 12, n, 64) for _ in range(2)]
        launch("pre_rope", (n, 4), 256, z, net.cos, net.sin, q, k, v, kv[i], n)
        a = F.scaled_dot_product_attention(q.transpose(1, 2), k, v, is_causal=True)
        y = block_tail(net, i, h, a.transpose(1, 2).reshape_as(h), F.linear)
    return y[0]


def decode_states(net, x, kv, slots, kernels):
    h = net.embed(x)
    y = net.blocks[0].attn_norm(h)
    # Lookup 的三行是连续三个位置。三候选是同一位置的三种可能，不能互相看见。
    angles = slots if kernels.lookup else slots[:1]
    cos = net.cos.index_select(0, angles)
    sin = net.sin.index_select(0, angles)
    for i, b in enumerate(net.blocks):
        z = project(y, b.attn.qkv.weight)
        q = kernels.rotate_store(z, cos, sin, slots, kv[i])
        a = kernels.attend(q, slots, kv[i]).transpose(1, 2).reshape_as(h)
        y = block_tail(net, i, h, a, project)
    return y[0]


class Stream:
    """每步从 CPU 收一个 ID，下一次调用前读完返回的 logits。"""

    @torch.inference_mode()
    def __init__(self, net, cap=128):
        validate_model(net)
        if not 1 <= cap <= 193:
            raise ValueError("输入长度超出预填范围。")
        self.net, self.cap = net, cap
        self.kv = net.embed.weight.new_zeros(12, 2, 4, 323, 64)
        self.pos = torch.ones(1, dtype=torch.long, device="cuda")
        self.kernels = Kernels(net, "both", rows=1)
        self.source = torch.ones(cap + 1, dtype=torch.int32, pin_memory=True)
        self.cpu = torch.ones(1, dtype=torch.int32, pin_memory=True)
        self.source[-1] = cap
        self.pre_ids = self.source.numpy()
        self.next_id = self.cpu.numpy()
        self.buf = torch.empty(32000, dtype=torch.float32, pin_memory=True)
        self.logits = self.buf.numpy()
        self.warm = self.source.cuda()
        self.inp = self.cpu.cuda()
        self.pg = capture(self._prefix)
        self.dg = capture(self._one)
        self.used = 0
        torch.cuda.synchronize()

    def _prefix(self):
        self.warm.copy_(self.source, non_blocking=True)
        self.pos.copy_(self.warm[-1:])
        # 不同长度共用一张图，取最后一个真实 token 的输出，不能直接拿最右一格。
        h = prefill_states(self.net, self.warm[:-1].view(1, -1), self.kv)
        out = F.linear(h.index_select(0, self.pos - 1), self.net.embed.weight)[0]
        self.buf.copy_(out, non_blocking=True)

    def _one(self):
        self.inp.copy_(self.cpu, non_blocking=True)
        h = decode_states(
            self.net, self.inp.view(1, 1), self.kv, self.pos, self.kernels
        )
        out = project(h, self.net.embed.weight)[0]
        self.pos.add_(1)
        self.buf.copy_(out, non_blocking=True)

    def replay(self, graph):
        graph.replay()
        torch.cuda.current_stream().synchronize()
        return self.logits

    def prefill(self, prefix):
        n = len(prefix)
        if not 1 <= n <= self.cap or min(prefix) < 0 or max(prefix) >= 32000:
            raise ValueError("输入长度或 ID 越界。")
        self.used = n
        self.pre_ids[:n] = prefix
        self.pre_ids[-1] = n
        return self.replay(self.pg)

    def one(self, token):
        if not 1 <= self.used < 321 or not 0 <= token < 32000:
            raise ValueError("请先预填，检查容量和 ID。")
        self.used += 1
        self.next_id[0] = token
        return self.replay(self.dg)


class Lookup(Stream):
    @torch.inference_mode()
    def __init__(self, net, cap=64):
        super().__init__(net, cap)
        self.triples = torch.ones(3, dtype=torch.int32, pin_memory=True)
        self.trip = self.triples.numpy()
        self.x3 = self.triples.cuda()
        self.offsets = torch.arange(3, device="cuda", dtype=torch.long)
        self.y3 = torch.empty(3, 32000, dtype=torch.float32, pin_memory=True)
        self.host3 = self.y3.numpy()
        self.chain = Kernels(net, "both", lookup=True)
        self.trigraph = capture(self._three)
        torch.cuda.synchronize()

    def _three(self):
        self.x3.copy_(self.triples, non_blocking=True)
        slots = self.pos + self.offsets
        h = decode_states(self.net, self.x3.view(1, 3), self.kv, slots, self.chain)
        self.y3.copy_(project(h, self.net.embed.weight), non_blocking=True)
        self.pos.add_(3)

    @staticmethod
    def draft(history):
        # 优先找最长的重复后缀。同样长时选最近、后面还有两个已知 token 的那次。
        n = len(history)
        for k in range(min(5, n - 2), 0, -1):
            suffix = history[-k:]
            for j in range(n - 2, k - 1, -1):
                if history[j - k : j] == suffix:
                    return history[j : j + 2]
        return None

    def verify(self, token, proposal):
        if (
            not 1 <= self.used <= 318
            or len(proposal) != 2
            or not all(0 <= i < 32000 for i in (token, *proposal))
        ):
            raise ValueError("连续三个位置放不进缓存，或 ID 越界。")
        self.trip[:] = [token, *proposal]
        self.trigraph.replay()
        torch.cuda.current_stream().synchronize()
        return self.host3

    def commit(self, take):
        if take not in (1, 2, 3):
            raise ValueError("必须保留已经确定的第一个 token。")
        self.used += take
        # 下次从第一个猜错的位置覆盖。丢弃的 K/V 留在后面，Attention 不会再读到。
        if take < 3:
            self.pos.fill_(self.used)


class Contrast(Decoder):
    @torch.inference_mode()
    def __init__(self, tok, net, buckets=(32, 48, 64, 128, 193)):
        validate_model(net)
        super().__init__(tok, net, fusion="both")
        self.ties = 0
        self.tied = torch.zeros(1, device="cuda", dtype=torch.bool)
        self.fallback = None
        self.token_cpu = torch.empty(1, dtype=torch.long, pin_memory=True)
        self.token = self.token_cpu.numpy()
        self.prefix = {}
        self.buckets = tuple(sorted(set(buckets)))
        if not self.buckets or self.buckets[0] < 1 or self.buckets[-1] > 193:
            raise ValueError("预填长度应在 1 到 193 之间。")
        for n in self.buckets:
            self.prepare(n)
        self.capture()
        torch.cuda.synchronize()

    def prepare(self, n):
        src = torch.ones(n + 1, dtype=torch.int32, pin_memory=True)
        src[-1] = n
        ids = src.cuda()

        def prefill():
            ids.copy_(src, non_blocking=True)
            self.pos.copy_(ids[-1:])
            h = prefill_states(self.net, ids[:-1].view(1, n), self.kv)
            self.history[:n].copy_(F.normalize(h, dim=-1))
            self.current.copy_(h.index_select(0, self.pos - 1))

        self.prefix[n] = src.numpy(), ids, capture(prefill)

    def _top3(self, logits):
        p = logits.index_fill(1, self.drop, -torch.inf).softmax(-1)
        tiles = torch.empty(125 * 4, device=p.device, dtype=torch.long)
        best = torch.empty((1, 3), device=p.device, dtype=torch.long)
        prob = p.new_empty(1, 3)
        launch("tiles", 125, 256, p, tiles)
        launch("best3", 1, 512, tiles, best, prob, self.tied)
        return prob, best

    def _step(self):
        logits = project(self.current, self.net.embed.weight)
        prob, candidates = self._top3(logits)
        slots = self.pos + self.offsets
        states = decode_states(self.net, candidates, self.kv, slots, self.kernels)
        directions = F.normalize(states, dim=-1)
        sim = directions @ self.history.T
        penalty = sim.masked_fill(self.columns >= self.pos, -torch.inf).amax(dim=1)
        scores = 0.4 * prob[0] - 0.6 * penalty
        winner = scores.argmax().reshape(1)
        chosen = self.kv.index_select(3, self.pos + winner)
        self.kv.index_copy_(3, self.pos, chosen)
        self.history.index_copy_(0, self.pos, directions.index_select(0, winner))
        self.current.copy_(states.index_select(0, winner))
        self.pos.add_(1)
        ok = torch.isfinite(logits).all() & torch.isfinite(scores).all()
        token = decision_token(candidates, winner, ok, self.tied)
        self.token_cpu.copy_(token, non_blocking=True)
        return logits, candidates, winner, scores, token

    @torch.inference_mode()
    def run(self, prompt, *, trace=None):
        api.validate_prompt(prompt)
        self._check_precision()
        ids = api.encode(self.tok, prompt)
        n = len(ids)
        if n > max(self.buckets):
            raise ValueError("请把 193 加入预填长度")
        cap = next(b for b in self.buckets if n <= b)
        src, _, g = self.prefix[cap]
        src[:n] = ids
        src[-1] = n
        trace_start = len(trace) if trace is not None else 0
        g.replay()
        text, generated = "", []
        for _ in range(api.MAX_NEW):
            self.graph.replay()
            if trace is not None:
                trace.append(tuple(t.clone() for t in self.outputs))
            torch.cuda.current_stream().synchronize()
            token = int(self.token[0])
            if token == -2:
                # 第四名也要检查，恰好卡在候选边界时，交给原来的 topk 重跑这一条。
                self.ties += 1
                if self.fallback is None:
                    self.fallback = Decoder(self.tok, self.net, fusion="both")
                if trace is not None:
                    del trace[trace_start:]
                return self.fallback.run(prompt, trace=trace)
            if token == 2:
                break
            if not 7 <= token < 32000:
                raise RuntimeError("候选无效")
            generated.append(token)
            text = self.tok.decode(generated, skip_special_tokens=False)
            if len(text.rstrip("\ufffd")) >= api.MAX_TEXT:
                break
        return text[: api.MAX_TEXT], generated


def decision_token(candidates, winner, ok, tied):
    # softmax 遇到 NaN 时也可能出现一整排相同的位模式。先报错，别把它当并列重试。
    chosen = candidates[0].index_select(0, winner)
    return torch.where(ok, torch.where(tied, -2, chosen), -1)
