
import unittest

import torch
from torch.nn import functional as F

from zh_lm.contrast import _states
from zh_lm.cuda_contrast import Decoder
from zh_lm.model import Config, Transformer


def small_model():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(314)
        cfg = Config(n_layers=2, d_model=32, d_ff=64, n_heads=4,
                     n_kv_heads=2, vocab_size=64, max_seq_len=512)
        return Transformer(cfg).eval()


class DecodeTests(unittest.TestCase):
    @torch.inference_mode()
    def test_three_candidates_share_only_the_prefix(self):
        net = small_model()
        c = net.cfg
        prefix = torch.tensor([[1, 11, 22, 33]])
        # 把空位填成 13。要是掩码漏了一格，它就可能混进 Attention 的结果。
        kv = torch.full((c.n_layers, 2, c.n_kv_heads, 10, c.head_dim), 13.)
        _states(net, prefix, kv, 0)
        slots = torch.tensor([4, 5, 6])
        columns = torch.arange(10)
        mask = (columns < 4) | (columns == slots[:, None])
        # 调换候选顺序只该换缓存槽位，三个候选的 RoPE 位置始终都是 4。
        for choices in ([17, 18, 19], [19, 17, 18]):
            tokens = torch.tensor([choices])
            h = _states(net, tokens, kv, 0, mask, slots=slots)
            expected = net(torch.cat([prefix.expand(3, -1), tokens.T], dim=1))[:, -1]
            torch.testing.assert_close(F.linear(h, net.embed.weight), expected)

    @unittest.skipUnless(torch.cuda.is_available(), "图回放需要 CUDA")
    @torch.inference_mode()
    def test_replay_updates_position_and_commits_one_candidate(self):
        before = torch.backends.cuda.matmul.allow_tf32
        self.addCleanup(setattr, torch.backends.cuda.matmul, "allow_tf32", before)
        torch.backends.cuda.matmul.allow_tf32 = False
        net = small_model().cuda()
        dec = Decoder(None, net)
        dec.capture()
        # 长输入跑满 128 步，最后一个候选正好写到缓存末尾。
        # 接着换短输入，故意不清缓存，检查旧数据会不会影响新请求的 logits。
        for n, steps in [(193, 128), (2, 5)]:
            ids = torch.tensor([[1] + [13] * (n - 1)], device="cuda")
            h = _states(net, ids, dec.kv, 0)
            dec.history[:n].copy_(F.normalize(h, dim=-1))
            dec.current.copy_(h[-1:])
            dec.pos.fill_(n)
            for _ in range(steps):
                dec.graph.replay()
                logits, candidates, winner, _, token = dec.outputs
                torch.testing.assert_close(logits, net(ids)[:, -1], atol=1e-5, rtol=1e-5)
                self.assertEqual(token.item(), candidates[0, winner.item()].item())
                ids = torch.cat((ids, token.reshape(1, 1)), dim=1)
            self.assertEqual(dec.pos.item(), n + steps)
            torch.testing.assert_close(F.linear(dec.current, net.embed.weight),
                                       net(ids)[:, -1], atol=1e-5, rtol=1e-5)
