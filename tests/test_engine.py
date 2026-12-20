import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from zh_lm.engine import Contrast, Lookup, decision_token, project
from zh_lm.generate import Generator, select
from zh_lm.model import build_model


class SelectionTests(unittest.TestCase):
    def test_proposal_prefers_longest_then_latest(self):
        self.assertIsNone(Lookup.draft([1, 7, 8, 9]))
        self.assertEqual(Lookup.draft([1, 7, 8, 9, 10, 8, 11, 12, 7, 8]), [9, 10])
        self.assertEqual(Lookup.draft([1, 7, 8, 9, 10, 7, 8, 11, 12, 7, 8]), [11, 12])

    def test_special_tokens_and_non_finite_scores(self):
        x = np.zeros(32000, dtype=np.float32)
        x[1], x[2], x[20] = 10, 2, 2
        self.assertEqual(select(x), 2)
        x[20] = 3
        self.assertEqual(select(x), 20)
        for value in (np.inf, -np.inf, np.nan):
            x[10] = value
            with self.assertRaises(RuntimeError):
                select(x)
        args = (torch.tensor([[7, 8, 9]]), torch.tensor([1]))
        for valid, tied, want in [
            (True, False, 8),
            (True, True, -2),
            (False, False, -1),
            (False, True, -1),
        ]:
            self.assertEqual(
                decision_token(*args, torch.tensor(valid), torch.tensor([tied])).item(),
                want,
            )

    def test_stopping_inside_proposal(self):
        # 三行一起算完不等于三个字都能留下。第二个字达到上限就得停。
        class Tiny:
            def prefill(self, ids):
                return [8]

            def draft(self, history):
                return [9, 10]

            def verify(self, token, proposal):
                return [[9], [10], [11]]

            def commit(self, n):
                self.kept = n

        class Tok:
            def decode(self, ids, **kw):
                return "春" * len(ids)

        gen = Generator.__new__(Generator)
        gen.tok, gen.method, gen.buckets = Tok(), "lookup", (32,)
        engine = Tiny()
        gen.prepare = lambda cap: engine
        with (
            patch("zh_lm.generate.api.encode", return_value=[1, 7]),
            patch("zh_lm.generate.select", side_effect=lambda scores: scores[0]),
            patch("zh_lm.generate.Decoder._check_precision"),
        ):
            with patch("zh_lm.generate.api.MAX_TEXT", 2):
                self.assertEqual(gen.run("开头"), ("春春", [8, 9]))
            with patch("zh_lm.generate.api.MAX_NEW", 3):
                self.assertEqual(gen.run("开头"), ("春春春", [8, 9, 10]))
            engine.verify = lambda *args: [[2], [10], [11]]
            self.assertEqual(gen.run("开头"), ("春", [8]))
            self.assertEqual(engine.kept, 1)


@unittest.skipUnless(
    torch.cuda.is_available()
    and (Path(torch.__file__).parent / "lib/nvrtc64_130_0.dll").exists(),
    "需要 Windows CUDA 13 和 NVRTC",
)
class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = torch.backends.cuda.matmul.allow_tf32
        cls.addClassCleanup(setattr, torch.backends.cuda.matmul, "allow_tf32", old)
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(472)
            cls.net = build_model().eval().cuda()

    @torch.inference_mode()
    def test_projection(self):
        for n in [1, 3]:
            b = self.net.blocks[0]
            for w in [
                b.attn.qkv.weight,
                b.attn.out.weight,
                b.gate_up.weight,
                b.down.weight,
                self.net.embed.weight,
            ]:
                x = torch.randn(n, w.size(1), device="cuda")
                torch.testing.assert_close(
                    project(x, w), F.linear(x, w), rtol=0, atol=0.0001
                )
                with self.assertRaises(ValueError):
                    project(x.half(), w)

    @torch.inference_mode()
    def test_lookup_and_rollback(self):
        d = Lookup(self.net, 193)
        with self.assertRaises(ValueError):
            d.one(7)
        with self.assertRaises(ValueError):
            d.prefill([32000])
        for length in (193, 2, 33, 193):
            ids = [1] + list(range(7, 7 + length - 1))
            for keep in (1, 2, 3):
                d.prefill(ids)
                trip = [51, 52, 53]
                checked = d.verify(trip[0], trip[1:]).copy()
                ref = self.net(torch.tensor([ids + trip], device="cuda"))[0, -3:]
                torch.testing.assert_close(
                    torch.from_numpy(checked).cuda(), ref, rtol=0, atol=0.001
                )
                d.commit(keep)
                # 刻意用大数污染被丢弃的缓存，下一步只能看到留下的部分。
                d.kv[:, :, :, d.used :] = 1e4
                result = d.one(107)
                expected = self.net(
                    torch.tensor([ids + trip[:keep] + [107]], device="cuda")
                )[0, -1]
                torch.testing.assert_close(
                    torch.from_numpy(result).cuda(), expected, rtol=0, atol=0.001
                )
        d.used = 319
        with self.assertRaises(ValueError):
            d.verify(51, [52, 53])

    @torch.inference_mode()
    def test_top3_boundary(self):
        d = Contrast(None, self.net, buckets=(32,))
        for vals, tied in [
            ([6.0, 6.0, 4.0, 3.0, 2.0], True),
            ([6.0, 5.0, 4.0, 4.0, 2.0], True),
            ([6.0, 5.0, 4.0, 3.0, 3.0], False),
        ]:
            logits = torch.full((1, 32000), -10.0, device="cuda")
            logits[0, 40:45] = torch.tensor(vals, device="cuda")
            prob, cand = d._top3(logits)
            self.assertEqual(bool(d.tied), tied)
            if not tied:
                self.assertEqual(cand.tolist(), [[40, 41, 42]])
                self.assertTrue(torch.isfinite(prob).all())
