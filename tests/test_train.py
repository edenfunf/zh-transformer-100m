from tempfile import NamedTemporaryFile
import unittest

import numpy as np
import torch

from zh_lm.continuation import WeightAverage, arrange
from zh_lm.data import Corpus
from zh_lm.model import Config, Transformer
from zh_lm.train import CFG, checkpoint, learning_rate, optimizer, restore, update


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(314)
        self.cfg = Config(2, 32, 64, 4, 2, vocab_size=40, max_seq_len=16)
        self.corpus = Corpus([np.array([1, 11+i, 12, 2] * 40, dtype="<u2")
                              for i in range(3)], batch=3, seq=16)

    def test_cosine(self):
        self.assertAlmostEqual(learning_rate(1, 4087), 0.0003 / 500)
        self.assertAlmostEqual(learning_rate(500, 2044051), 0.0003)
        self.assertAlmostEqual(learning_rate(122332, CFG["first_budget"]), 0.00003)

    def test_state_restoration(self):
        a = Transformer(self.cfg)
        opt_a = optimizer(a)
        before = a.embed.weight.detach().clone()
        batch, n = self.corpus.batch(0, 48)
        loss, norm = update(a, opt_a, batch, n, 3e-4)
        self.assertTrue(torch.isfinite(loss) and norm > 0)
        self.assertFalse(torch.equal(before, a.embed.weight))
        with NamedTemporaryFile() as f:
            torch.save(checkpoint(a, opt_a, self.corpus, 1, n), f)
            f.seek(0)
            saved = torch.load(f, map_location="cpu", weights_only=True)
        # 刚加载时就算漏了 AdamW，两边的权重也一样。再更新一步才看得出来。
        b = Transformer(self.cfg)
        opt_b = optimizer(b)
        self.assertEqual(restore(b, opt_b, saved, self.corpus), (1, n))
        batch, n = self.corpus.batch(1, 48)
        for net, opt in ((a, opt_a), (b, opt_b)):
            update(net, opt, batch, n, 3e-5, isolate=True)
        for x, y in zip(a.parameters(), b.parameters(), strict=True):
            self.assertTrue(torch.equal(x, y))
        self.corpus.streams[0][1] += 1
        with self.assertRaisesRegex(ValueError, "前缀"):
            restore(b, opt_b, saved, self.corpus)

    def test_same_gradient_different_adam_state(self):
        keep = Transformer(self.cfg)
        history = optimizer(keep)
        batch, n = self.corpus.batch(0, 48)
        update(keep, history, batch, n, 3e-4)

        reset = Transformer(self.cfg)
        reset.load_state_dict(keep.state_dict())
        fresh = optimizer(reset)
        self.assertFalse(fresh.state)
        self.assertEqual(history.state_dict()["param_groups"], fresh.state_dict()["param_groups"])

        # update 留在 .grad 里的是裁剪后的梯度，也就是 AdamW 真正用到的值。
        batch, n = self.corpus.batch(1, 48)
        a = update(keep, history, batch, n, 3e-5, isolate=True)
        b = update(reset, fresh, batch, n, 3e-5, isolate=True)
        self.assertTrue(torch.equal(a, b))  # loss 和裁剪前的梯度范数
        for x, y in zip(keep.parameters(), reset.parameters(), strict=True):
            self.assertTrue(torch.equal(x.grad, y.grad))
        self.assertFalse(torch.equal(keep.embed.weight, reset.embed.weight))

    def test_missing_embedding_history(self):
        net = Transformer(self.cfg)
        opt = optimizer(net)
        batch, n = self.corpus.batch(0, 48)
        update(net, opt, batch, n, 3e-4)
        saved = checkpoint(net, opt, self.corpus, 1, n)
        adam = saved["optimizer"]
        self.assertIs(next(net.parameters()), net.embed.weight)
        first = adam["param_groups"][0]["params"][0]
        del adam["state"][first]

        # 剩下 13 份记录的步数全对，旧检查会让 Embedding 从零攒动量。
        for corpus in (None, self.corpus):
            with self.subTest(resume=corpus is not None):
                other = Transformer(self.cfg)
                before = other.embed.weight.detach().clone()
                with self.assertRaisesRegex(ValueError, r"AdamW.*embed\.weight"):
                    restore(other, optimizer(other), saved, corpus)
                self.assertTrue(torch.equal(before, other.embed.weight))

    def test_invalid_adam_checkpoint(self):
        net = Transformer(self.cfg)
        opt = optimizer(net)
        batch, n = self.corpus.batch(0, 48)
        update(net, opt, batch, n, 3e-4)
        saved = checkpoint(net, opt, self.corpus, 1, n)
        adam = saved.pop("optimizer")
        group = adam["param_groups"][0]
        ids = group["params"]
        states = adam["state"]
        last = ids[-1]

        def reject(case, **changes):
            with self.subTest(case=case):
                other = Transformer(self.cfg)
                broken = dict(saved, optimizer=dict(adam, **changes))
                with self.assertRaisesRegex(ValueError, "AdamW"):
                    restore(other, optimizer(other), broken)

        with self.assertRaisesRegex(ValueError, "AdamW"):
            restore(net, opt, saved)
        reject("empty", state={})
        reject("extra", state={**states, -1: states[last]})
        wrong_id = states.copy()
        wrong_id[-1] = wrong_id.pop(last)
        reject("wrong id, same count", state=wrong_id)
        reject("duplicate", param_groups=[dict(group, params=ids[:-1] + [ids[0]])])
        for key in ("step", "exp_avg", "exp_avg_sq"):
            entry = states[last].copy()
            del entry[key]
            reject(key, state={**states, last: entry})
        reject("wrong step", state={**states, last: dict(states[last], step=torch.tensor(2.0))})
        reject("wrong shape", state={**states, last: dict(states[last], exp_avg_sq=torch.zeros(1))})

    def test_before_first_update(self):
        net = Transformer(self.cfg)
        saved = checkpoint(net, optimizer(net), self.corpus, 0, 0)
        other = Transformer(self.cfg)
        self.assertEqual(restore(other, optimizer(other), saved, self.corpus), (0, 0))

    def test_average_keeps_live_parameters_unchanged(self):
        net = torch.nn.Linear(1, 1, bias=False)
        avg = WeightAverage()
        with self.assertRaises(ValueError):
            avg.apply(net)
        with torch.no_grad():
            for value in (1.0, 4.0, 7.0):
                net.weight.fill_(value)
                avg.add(net)
                # 收集平均权重不能改动正在训练的参数，否则下一步就从平均值出发了。
                self.assertEqual(net.weight.item(), value)
        self.assertEqual(avg.count, 3)
        self.assertEqual(avg.sums["weight"].dtype, torch.float64)
        avg.apply(net)
        self.assertEqual(net.weight.item(), 4.0)

    def test_continuation_changes_only_order(self):
        # 每行给一个唯一 ID，按来源排回去就能看出有没有漏行、重复或混用数据。
        ids = np.arange(3 * 2048, dtype="<u2").reshape(3, 2048) + 7
        rows = np.broadcast_to(ids[..., None], (3, 2048, 513))
        a, b = arrange(rows, 743003), arrange(rows, 743021)
        self.assertFalse(np.array_equal(a, b))
        for batches in (a, b):
            columns = batches[:, :, 0].reshape(-1, 3)
            np.testing.assert_array_equal(np.sort(columns, axis=0), ids.T)


if __name__ == "__main__":
    unittest.main()
