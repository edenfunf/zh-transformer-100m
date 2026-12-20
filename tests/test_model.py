import unittest

import torch
from torch.nn import functional as F

from zh_lm.contrast import _states
from zh_lm.model import Config, Transformer, apply_rope, build_model, document_mask


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(314)
            cfg = Config(n_layers=2, d_model=32, d_ff=64, n_heads=4,
                         n_kv_heads=2, vocab_size=64, max_seq_len=16)
            cls.net = Transformer(cfg).eval()

    def test_release_parameter_count(self):
        # 这里只核对参数量，放在 meta 上就不用真分配近 400 MB 内存。
        with torch.device("meta"):
            net = build_model()
        self.assertEqual(sum(p.numel() for p in net.parameters()), 100_092_672)
        self.assertEqual(net.embed.weight.shape, (32_000, 768))
        self.assertEqual(len(net.blocks), 12)

    def test_rope(self):
        x = torch.arange(1, 9, dtype=torch.float32)
        rotated = apply_rope(x, self.net.cos, self.net.sin)
        torch.testing.assert_close(rotated[0], x)
        torch.testing.assert_close(rotated.norm(dim=-1), x.norm().expand(len(rotated)))
        # 配错维度也能保持向量长度。这个小模型每个 head 有 8 维，第 0 维得和第 4 维配对。
        angle = torch.tensor(1.0)
        torch.testing.assert_close(rotated[1, 0], x[0] * angle.cos() - x[4] * angle.sin())

    @torch.inference_mode()
    def test_future_tokens_cannot_change_prefix(self):
        ids = torch.tensor([[1, 11, 12, 13, 14]])
        for isolate in (False, True):
            with self.subTest(isolate=isolate):
                full = self.net(ids, isolate=isolate)
                prefix = self.net(ids[:, :3], isolate=isolate)
                torch.testing.assert_close(full[:, :3], prefix)

    @torch.inference_mode()
    def test_previous_document_only_affects_open_attention(self):
        # 从第二个 BOS 就开始比 logits。漏掉这里，就漏测了新文章第一个 token 的预测。
        ids = torch.tensor([[1, 11, 2, 1, 22, 23], [1, 44, 2, 1, 22, 23]])
        self.assertEqual(document_mask(ids)[0, 0, 4].tolist(),
                         [False, False, False, True, True, False])
        open_logits = self.net(ids)[:, 3:]
        self.assertGreater((open_logits[0] - open_logits[1]).abs().max().item(), 1e-5)
        isolated = self.net(ids, isolate=True)[:, 3:]
        torch.testing.assert_close(isolated, self.net(ids[:, 3:]))

    @torch.inference_mode()
    def test_cached_logits_match_full_recomputation(self):
        net, c = self.net, self.net.cfg
        kv = torch.empty(c.n_layers, 2, c.n_kv_heads, c.max_seq_len, c.head_dim)
        prefix = torch.tensor([[1, 11, 22, 33]])

        def cached(ids, start, mask=None):
            return F.linear(_states(net, ids, kv, start, mask), net.embed.weight)

        torch.testing.assert_close(cached(prefix[:, :3], 0), net(prefix[:, :3])[0])
        torch.testing.assert_close(cached(prefix[:, 3:], 3), net(prefix)[:, -1])

        # 每个候选单独拼上前文重算。共用缓存时，另外两个候选不该影响它的 logits。
        choices = torch.tensor([[15, 16, 17]])
        mask = torch.cat((torch.ones(3, 4, dtype=torch.bool), torch.eye(3, dtype=torch.bool)), dim=1)
        sequences = torch.cat((prefix.expand(3, -1), choices.T), dim=1)
        torch.testing.assert_close(cached(choices, 4, mask), net(sequences)[:, -1])


if __name__ == "__main__":
    unittest.main()
