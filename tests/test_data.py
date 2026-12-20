import hashlib
import io
import json
import unittest
from unittest.mock import Mock

import numpy as np
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from zh_lm.data import Corpus, encode_file


class EncodingTest(unittest.TestCase):
    def setUp(self):
        # 词表里把多段文章和单独的段落分开编号，拆错文档时就能看出差别。
        vocab = {f"<{i}>": i for i in range(7)}
        vocab.update({"甲\n乙": 7, "甲": 8, "乙": 9, "丙": 10})
        self.tokenizer = Tokenizer(WordLevel(vocab, unk_token="<0>"))

    def encode(self, lines, **kwargs):
        path = Mock()
        path.open.return_value = io.StringIO(lines)
        output = io.BytesIO()
        stats = encode_file(path, output, self.tokenizer, **kwargs)
        return stats, np.frombuffer(output.getvalue(), dtype="<u2").tolist()

    def test_jsonl_preserves_paragraphs(self):
        lines = "\n".join(json.dumps({"text": t}) for t in (" 甲\n乙 ", "丙"))
        self.assertEqual(self.encode(lines, input_format="jsonl"), ((2, 4), [1, 7, 2, 1, 10, 2]))
        self.assertEqual(self.encode("甲\n乙"), ((2, 4), [1, 8, 2, 1, 9, 2]))

    def test_jsonl_reports_bad_record(self):
        for bad in ("{", "[]", "{}", '{"text": 1}'):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "第 2 行"):
                self.encode('{"text":"甲"}\n' + bad, input_format="jsonl")


class CorpusTest(unittest.TestCase):
    def setUp(self):
        # 三份语料的 ID 各错开一万，拿错来源时能直接从数值看出来。
        self.streams = [
            np.arange(4098, dtype="<u2") + 10000 * i + 7 for i in range(3)
        ]
        for s in self.streams:
            s[0], s[12], s[13], s[-1] = 1, 2, 1, 2
        self.corpus = Corpus(self.streams)

    def test_rotation_and_alignment(self):
        self.assertEqual(self.corpus.capacity, 3)
        batches = [self.corpus.batch(step, 4096) for step in range(3)]
        self.assertEqual(sum(n for _, n in batches), 3 * 4096 - 3)
        inputs = torch.cat([pair[0] for pair, _ in batches])
        targets = torch.cat([pair[1] for pair, _ in batches])
        for t in (inputs, targets):
            self.assertEqual(t.shape, (24, 512))
            self.assertEqual(t.device.type, "cpu")
            self.assertEqual(t.dtype, torch.long)
        for i, s in enumerate(self.streams):
            # 把同一来源的 8 行拼回去，专门查行与行之间有没有漏掉或重复一个 token。
            np.testing.assert_array_equal(inputs[i::3].flatten().numpy(), s[:4096])
            expected = s[1:4097].astype(np.int64)
            expected[expected == 1] = -100
            np.testing.assert_array_equal(targets[i::3].flatten().numpy(), expected)
        self.assertEqual(targets[0, 11].item(), 2)
        self.assertEqual(targets[0, 12].item(), -100)

    def test_last_partial_budget(self):
        (_, y), count = self.corpus.batch(0, 23)
        self.assertEqual(count, 23)
        self.assertEqual((y != -100).sum().item(), count)
        # 前 23 格里有一个 BOS，凑够 23 个有效标签得用到第 24 格。
        self.assertEqual(y[0, 23].item(), self.streams[0][24])
        self.assertTrue((y.flatten()[24:] == -100).all())

    def test_fingerprint_matches_consumed_prefix(self):
        hashes = {}
        for name, stream, rows in zip(("mini", "edu", "sky"), self.streams, (3, 3, 2)):
            hashes[name] = hashlib.sha256(stream[:rows * 512 + 1].tobytes()).hexdigest()
        expected = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
        self.assertEqual(self.corpus.fingerprint(1), expected)
        # 第三份语料只读了两行。下标 1024 是最后一个标签，1025 还没读到。
        # 只有改到 1024 才应该让校验失败。
        self.streams[2][1025] = 10
        self.assertEqual(self.corpus.fingerprint(1), expected)
        self.streams[2][1024] = 10
        self.assertNotEqual(self.corpus.fingerprint(1), expected)

    def test_custom_shape_and_limits(self):
        streams = [s[:n] for s, n in zip(self.streams, (9, 17, 25))]
        corpus = Corpus(streams, batch=2, seq=4)
        self.assertEqual(corpus.capacity, 3)
        (x, y), n = corpus.batch(1, 8)
        self.assertEqual(n, 8)
        self.assertEqual(x.shape, (2, 4))
        self.assertEqual(x[0, 0].item(), streams[2][0])
        self.assertEqual(y[1, 3].item(), streams[0][8])
        with self.assertRaises(IndexError):
            corpus.batch(3, 8)
        with self.assertRaises(ValueError):
            corpus.batch(0, 0)
        with self.assertRaises(ValueError):
            corpus.fingerprint(4)


if __name__ == "__main__":
    unittest.main()
