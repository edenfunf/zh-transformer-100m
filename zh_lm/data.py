"""把清洗好的文章按原顺序编码。单行文章用 TXT，多段文章用 JSONL，三路分开存。"""

import argparse
import hashlib
import json
from operator import index
from pathlib import Path

import numpy as np
import torch


SOURCES = ("mini", "edu", "sky")
TOKENIZER_SHA256 = "55d543aedc2567d2083309e6062414dfcaeb384fcc4153c8ce726da71d99e992"
BOS, EOS, IGNORE = 1, 2, -100


def load_streams(directory):
    streams = []
    for name in SOURCES:
        path = Path(directory) / f"{name}.bin"
        size = path.stat().st_size
        if size < 6 or size % 2:
            raise ValueError(f"{path} 太短或字节数是奇数，读不出完整的 uint16 文档")
        # 语料按需从磁盘读，恢复断点时也不用先把整份文件搬进内存。
        stream = np.memmap(path, mode="r", dtype="<u2")
        if stream[0] != BOS or stream[-1] != EOS:
            raise ValueError(f"{path} 开头缺 BOS 或结尾缺 EOS")
        streams.append(stream)
    return streams


class Corpus:

    def __init__(self, streams, batch=8, seq=512):
        self.streams = tuple(streams)
        if len(self.streams) != len(SOURCES):
            raise ValueError("这里要三路数据，依次是 mini、edu、sky")
        self.batch_size, self.seq = index(batch), index(seq)
        if self.batch_size <= 0 or self.seq <= 0:
            raise ValueError("每批至少要有一行，每行至少要有一个位置")
        for stream in self.streams:
            if stream.ndim != 1 or stream.dtype != np.dtype("<u2") or not len(stream):
                raise ValueError("每路放一个非空的一维数组，按小端 uint16 存")
        width = self.batch_size * self.seq
        # 每批 8 行，第一批按 3、3、2 取。连续 3 批才正好每份语料各取 8 行。
        # 按最短的一份算完整轮数，免得最后只剩一两种语料。
        self.capacity = len(SOURCES) * min((len(s) - 1) // width for s in self.streams)

    def fingerprint(self, updates):
        updates = index(updates)
        if not 0 <= updates <= self.capacity:
            raise ValueError("按当前这三份语料，跑不到这个步数")
        rows = updates * self.batch_size
        hashes = {}
        # 中途暂停时，三份语料可能读到了不同位置。只核对各自读过的部分，
        # 这样在文件末尾追加文章也能从原断点继续。
        for i, (name, stream) in enumerate(zip(SOURCES, self.streams)):
            consumed = (rows + len(SOURCES) - 1 - i) // len(SOURCES)
            # 最后一行还多读了一个 token 当标签，校验时别漏掉它。
            prefix = stream[:consumed * self.seq + 1]
            hashes[name] = hashlib.sha256(np.ascontiguousarray(prefix)).hexdigest()
        return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()

    def batch(self, step, remaining):
        step, remaining = index(step), index(remaining)
        if not 0 <= step < self.capacity:
            raise IndexError("这一步已经凑不齐一轮数据了")
        if remaining <= 0:
            raise ValueError("剩下要预测的词元数得大于 0")
        rows = []
        for j in range(step * self.batch_size, (step + 1) * self.batch_size):
            offset, source = divmod(j, len(SOURCES))
            start = offset * self.seq
            # 同一份语料每次读 513 个 token，只往前走 512 个。
            # 最后一个标签正好是下一行的第一个输入。
            rows.append(self.streams[source][start:start + self.seq + 1])
        tokens = np.stack(rows).astype(np.int64)
        # 切片和输入共用内存。先复制标签，否则下面的 -100 会把输入里的 BOS 一起改掉。
        targets = tokens[:, 1:].copy()
        targets[targets == BOS] = IGNORE
        valid = np.flatnonzero(targets != IGNORE)
        if not len(valid):
            raise ValueError("这一批的标签全被跳过了，算不了损失")
        # 最后一批按有效标签数截断。直接截前 remaining 格，碰上 BOS 就会少算。
        targets.flat[valid[remaining:]] = IGNORE
        inputs = torch.from_numpy(tokens[:, :-1].copy())
        return (inputs, torch.from_numpy(targets)), min(len(valid), remaining)


def encode_file(path, output, tokenizer, *, input_format="txt"):
    if input_format not in ("txt", "jsonl"):
        raise ValueError("输入格式只支持 txt 或 jsonl")
    documents = targets = 0
    with path.open(encoding="utf-8-sig") as source:
        for line_no, line in enumerate(source, 1):
            text = line.strip()
            if not text:
                continue
            if input_format == "jsonl":
                try:
                    record = json.loads(text)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path} 第 {line_no} 行不是有效的 JSON") from exc
                if not isinstance(record, dict) or not isinstance(record.get("text"), str):
                    raise ValueError(f"{path} 第 {line_no} 行需要一个带字符串 text 字段的对象")
                # 只去掉整篇首尾的空白，保留段落间的换行。每篇只加一对 BOS 和 EOS。
                text = record["text"].strip()
                if not text:
                    continue
            ids = tokenizer.encode(text, add_special_tokens=False).ids
            if not ids or min(ids) < 7 or max(ids) >= 32000:
                raise ValueError(f"{path} 第 {line_no} 行分词后为空，或含有 7 到 31999 以外的编号")
            if tokenizer.decode(ids, skip_special_tokens=False) != text:
                raise ValueError(f"{path} 第 {line_no} 行分完词再解码，和原文对不上")
            output.write(np.asarray([BOS, *ids, EOS], dtype="<u2").tobytes())
            documents += 1
            # 算上 EOS，让模型也学会什么时候停。
            targets += len(ids) + 1
    if not documents:
        raise ValueError(f"{path} 里没读到一篇非空文章")
    return documents, targets


def prepare_streams(input_dir, output_dir, tokenizer_path, *, input_format="txt"):
    from tokenizers import Tokenizer

    raw = Path(tokenizer_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != TOKENIZER_SHA256:
        raise ValueError("分词器的 SHA-256 和初训用的那份对不上")
    tokenizer = Tokenizer.from_str(raw.decode("utf8"))
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    created = []
    stats = {}
    try:
        for name in SOURCES:
            dest = output_dir / f"{name}.bin"
            # 如果第二份语料处理失败，回滚时只能删掉这次新建的文件。
            with dest.open("xb") as f:
                created.append(dest)
                stats[name] = encode_file(input_dir / f"{name}.{input_format}", f, tokenizer,
                                          input_format=input_format)
    except BaseException:
        for dest in created:
            dest.unlink(missing_ok=True)
        raise
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="mini、edu、sky 三个同格式文件所在的目录")
    parser.add_argument("--format", choices=("txt", "jsonl"), default="txt",
                        help="默认 .txt 每行一篇。多段文章用 .jsonl，每行一个带 text 字段的对象")
    parser.add_argument("--output", required=True, type=Path, help="三个 .bin 文件放到这里，重名就停")
    parser.add_argument("--tokenizer", required=True, type=Path, help="初训用的那份 tokenizer.json")
    args = parser.parse_args()
    stats = prepare_streams(args.input, args.output, args.tokenizer, input_format=args.format)
    for name, (docs, count) in stats.items():
        print(f"{name}.bin　{docs:,} 篇，去掉 BOS 后有 {count:,} 个词元")
    print(f"按每批 8 行、每行 512 个位置算，三路能跑 {Corpus(load_streams(args.output)).capacity:,} 步")


if __name__ == "__main__":
    main()
