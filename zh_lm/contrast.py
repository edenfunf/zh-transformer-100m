from time import perf_counter

K = 3
# 特殊 token 里留着 EOS（2），模型才有机会自己停下来。
DROP = [0, 1, 3, 4, 5, 6]


def _states(net, x, kv, start, mask=None, *, slots=None, kernels=None):
    from .model import apply_rope
    from torch.nn import functional as F

    h = net.embed(x)
    _, n, d = h.shape
    # 前文占了 0 到 9 时，三个候选试的都是位置 10。
    # K/V 要分三格存，RoPE 用的却是同一个角度。
    if slots is None:
        end = start + n
        stop = end if mask is None else start + 1
        cos, sin = net.cos[start:stop], net.sin[start:stop]
    else:
        # 图回放时缓存长度固定，哪些格子能读由 mask 决定。
        end = kv.size(-2)
        cos = net.cos.index_select(0, slots[:1])
        sin = net.sin.index_select(0, slots[:1])
    group = net.cfg.n_heads // net.cfg.n_kv_heads
    for i, block in enumerate(net.blocks):
        a = block.attn
        z = a.qkv(block.attn_norm(h))
        key, val = kv[i].unbind(0)
        if kernels is not None and kernels.rope:
            q = kernels.rotate_store(z, cos, sin, slots, kv[i])
        else:
            q, k, v = (p.reshape(1, n, -1, a.head_dim).transpose(1, 2)
                       for p in z.split((d, a.kv_dim, a.kv_dim), dim=-1))
            q = apply_rope(a.q_norm(q), cos, sin)
            rotated = apply_rope(a.k_norm(k), cos, sin)[0]
            if slots is None:
                key[:, start:end].copy_(rotated)
                val[:, start:end].copy_(v[0])
            else:
                key.index_copy_(1, slots, rotated)
                val.index_copy_(1, slots, v[0])
        if kernels is not None and kernels.attention:
            y = kernels.attend(q, slots, kv[i])
        else:
            # 带缓存只补一个 token 时，Q 只有一行，K 却包含整段前文。
            # 这时开 is_causal，三角掩码从左上角对齐，Q 就只能看到第一格。
            y = F.scaled_dot_product_attention(
                q, key[None, :, :end].repeat_interleave(group, dim=1),
                val[None, :, :end].repeat_interleave(group, dim=1),
                attn_mask=mask, is_causal=(start == 0 and mask is None))
        h = h + a.out(y.transpose(1, 2).reshape(1, n, d))
        gate, up = block.gate_up(block.ff_norm(h)).chunk(2, dim=-1)
        h = h + block.down(F.silu(gate) * up)
    return net.norm(h)[0]


def generate(torch, tokenizer, net, ids, name, max_new=40, max_text=64, debug=None):
    from torch.nn import functional as F

    c = net.cfg
    weight = net.embed.weight
    if (net.training or weight.dtype != torch.float32 or weight.device.type != "cpu"
            or torch.is_autocast_enabled("cpu")):
        raise ValueError("对比搜索用 CPU 和 FP32。模型要切到 eval 模式，并关掉自动混合精度。")
    if not ids or ids[0] != 1 or any(not 7 <= t < c.vocab_size for t in ids[1:]):
        raise ValueError("第一个词元得是 BOS，后面只能接普通词元。")
    used = len(ids)
    capacity = used + max_new
    if not 1 <= max_new <= 128 or not 1 <= max_text <= 64 or capacity > c.max_seq_len:
        raise ValueError("生成长度要在 1 到 128 个词元、1 到 64 个字之间，连同开头还得放得进上下文。")

    generated = []
    text = ""
    with torch.inference_mode():
        start = perf_counter()
        # 最后一步也要同时试三个候选，给另外两个多留两格。
        kv = weight.new_empty((c.n_layers, 2, c.n_kv_heads, capacity + K - 1, c.head_dim))
        history = weight.new_empty((capacity, c.d_model))
        prefill = _states(net, torch.tensor([ids], dtype=torch.long, device="cpu"), kv, 0)
        history[:used].copy_(F.normalize(prefill, dim=-1))
        current = prefill[-1:]
        diagonal = torch.eye(K, device="cpu", dtype=torch.bool)
        for _ in range(max_new):
            logits = F.linear(current, weight)
            if not torch.isfinite(logits).all():
                raise RuntimeError("模型算出的 logits 里有 NaN 或无穷大。")
            logits[:, DROP] = -torch.inf
            prob, candidates = logits.softmax(-1).topk(K, dim=-1)
            # 候选之间不能互相看。否则把同三个词换个顺序，分数都可能变。
            mask = torch.ones((K, used + K), dtype=torch.bool, device="cpu")
            mask[:, used:] = diagonal
            states = _states(net, candidates, kv, used, mask)
            directions = F.normalize(states, dim=-1)
            # 用隐藏状态的余弦相似度惩罚重复。这样即使换了词，也可能因为太像前文而被扣分。
            penalty = (directions @ history[:used].T).amax(dim=1)
            scores = .4 * prob[0] - .6 * penalty
            if not torch.isfinite(scores).all():
                raise RuntimeError("有个候选的分数是 NaN 或无穷大。")
            winner = int(scores.argmax())
            token = int(candidates[0, winner])
            if token == 2:
                break
            if not 7 <= token < c.vocab_size:
                raise RuntimeError("选到了正文里不该出现的特殊词元。")
            # 下轮只认前 used + 1 格。第二或第三个候选胜出时，得把它的 K/V 挪回来。
            if winner:
                kv[:, :, :, used].copy_(kv[:, :, :, used + winner])
            history[used].copy_(directions[winner])
            current = states[winner:winner + 1]
            used += 1
            generated.append(token)
            text = tokenizer.decode(generated, skip_special_tokens=False)
            if len(text.rstrip("\ufffd")) >= max_text:
                break
        elapsed = perf_counter() - start
    if debug is not None:
        debug["ids"] = generated
    return dict(model=name, text=text[:max_text], tokens=len(generated), seconds=round(elapsed, 6))
