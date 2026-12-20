from dataclasses import dataclass
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@dataclass(frozen=True)
class Config:
    n_layers: int
    d_model: int
    d_ff: int
    n_heads: int
    n_kv_heads: int
    vocab_size: int
    max_seq_len: int
    rope_theta: float = 10000.0
    eps: float = 1e-6
    init_std: float = 0.02

    @property
    def head_dim(self):
        return self.d_model // self.n_heads


def apply_rope(x, cos, sin):
    # RoPE 按前后两半配对。正式模型每个 head 有 64 维，第 0 维配第 32 维。
    # 换成相邻配对，权重能照常加载，同一句话的 Attention 分数却会变。
    left, right = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-right, left), dim=-1) * sin


def document_mask(ids):
    # 我试过只跳过 BOS 的 loss，改了上一篇，下一篇的 logits 还是会变。
    # BOS 负责预测新文章的第一个 token，从这里就得挡住上一篇。
    doc = ids.eq(1).long().cumsum(-1)
    pos = torch.arange(ids.size(1), device=ids.device)
    causal = pos[:, None] >= pos[None, :]
    same = doc[:, :, None] == doc[:, None, :]
    return (causal & same)[:, None].contiguous()


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.head_dim = cfg.head_dim
        self.kv_dim = cfg.n_kv_heads * cfg.head_dim
        self.groups = cfg.n_heads // cfg.n_kv_heads
        self.qkv = nn.Linear(cfg.d_model, cfg.d_model + 2 * self.kv_dim, bias=False)
        # 手写的 RoPE kernel 会跳过这两层，所以 fusion.py 要检查它们仍是 Identity。
        self.q_norm = nn.Identity()
        self.k_norm = nn.Identity()
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x, cos, sin, allowed):
        b, t, d = x.shape
        # 正式模型有 12 个 Q head，K、V 各 4 个，所以按 768、256、256 拆。
        q, k, v = self.qkv(x).split((d, self.kv_dim, self.kv_dim), dim=-1)
        q = q.view(b, t, -1, self.head_dim).transpose(1, 2)
        k = k.view(b, t, -1, self.head_dim).transpose(1, 2)
        v = v.view(b, t, -1, self.head_dim).transpose(1, 2)
        q = apply_rope(self.q_norm(q), cos, sin)
        k = apply_rope(self.k_norm(k), cos, sin)
        # 相邻的三个 Q head 共用一组 K/V。换成 repeat 会让四组 K/V 轮着排，配对就错了。
        y = F.scaled_dot_product_attention(
            q, k.repeat_interleave(self.groups, dim=1), v.repeat_interleave(self.groups, dim=1),
            attn_mask=allowed, is_causal=allowed is None,
        )
        return self.out(y.transpose(1, 2).reshape(b, t, d))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attn_norm = nn.RMSNorm(cfg.d_model, eps=cfg.eps)
        self.attn = Attention(cfg)
        self.ff_norm = nn.RMSNorm(cfg.d_model, eps=cfg.eps)
        self.gate_up = nn.Linear(cfg.d_model, 2 * cfg.d_ff, bias=False)
        self.down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x, cos, sin, allowed):
        x = x + self.attn(self.attn_norm(x), cos, sin, allowed)
        gate, up = self.gate_up(self.ff_norm(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * up)


class Transformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if cfg.d_model % cfg.n_heads or cfg.n_heads % cfg.n_kv_heads or cfg.head_dim % 2:
            raise ValueError("隐藏维度要能平分给查询头，查询头要能平分给键值头，每头维度还得是偶数")
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        # 下面会重新初始化 Embedding，这行仍得留着。删掉会改变随机数序列，
        # 即使用同一个 seed 314，也复现不了当时各层的初始权重。
        nn.init.normal_(self.embed.weight, std=0.02)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = nn.RMSNorm(cfg.d_model, eps=cfg.eps)
        freq = cfg.rope_theta ** (-torch.arange(0, cfg.head_dim, 2).float() / cfg.head_dim)
        angles = torch.outer(torch.arange(cfg.max_seq_len).float(), freq).repeat(1, 2)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=cfg.init_std)

    def forward(self, ids, *, isolate=False):
        t = ids.size(1)
        if not 0 < t <= self.cfg.max_seq_len:
            raise ValueError("这段输入比预先算好的 RoPE 位置还长")
        h = self.embed(ids)
        cos, sin = self.cos[:t], self.sin[:t]
        if torch.is_autocast_enabled(h.device.type):
            dtype = torch.get_autocast_dtype(h.device.type)
            cos, sin = cos.to(dtype), sin.to(dtype)
        # 这组对照只改 Attention 能看到哪些 token，遇到 BOS 也不重置位置编号。
        allowed = document_mask(ids) if isolate else None
        for block in self.blocks:
            h = block(h, cos, sin, allowed)
        # LM Head 直接用 Embedding 这张表，省下 32,000 × 768 个参数。
        return F.linear(self.norm(h), self.embed.weight)


def build_model():
    cfg = Config(**json.loads((CONFIGS / "model.json").read_bytes()))
    net = Transformer(cfg)
    if sum(p.numel() for p in net.parameters()) != 100_092_672:
        raise ValueError("按当前配置建出来的模型，参数量和原来的 100,092,672 对不上")
    return net
