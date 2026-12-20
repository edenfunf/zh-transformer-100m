# 运行与测试

我用的是 Python 3.13、PyTorch 2.12.1 和 CUDA 13.0。所有命令都在仓库根目录运行。

## 测试与分数复算

这几项只需要源码。`--smoke` 用三句话和一个两层模型跑一步，打印输入、标签、loss 和梯度。没有 CUDA 时会跳过 GPU 测试。

```bash
python -m pip install -r requirements.txt
python -m zh_lm.train --smoke
python -m unittest discover -s tests -v
```

用仓库里的原始记录重算评测分数和推理耗时。

```bash
python evaluation/data/verify.py
python evaluation/data/verify_controls.py
python docs/performance/check.py
python docs/performance/verify_optimized.py --interval
```

## 中文续写

续写和 GPU 推理对照都要用到 `assets/M.pt` 和 `assets/tokenizer.json`。这两个文件只放在本地运行包里。

```bash
python -X utf8 -m zh_lm.inference --method contrast --text "每当春天来临，"
```

默认在 CPU 上用 Contrastive Search。`--method greedy` 每步选概率最高的 token，`--method score` 只算输入文本的 BPB。

开头上限是 160 个字符、192 个正文 token。续写遇到 EOS、写满 64 字或生成 128 个 token 就停。

## GPU 续写

我在 Windows、RTX 5070 和自带 NVRTC 13 的 PyTorch 上跑了这三种方式。需要原版 `assets/M.pt` 和 `assets/tokenizer.json`。文件放在别处时可以传 `--assets` 指定目录。

```bash
python -X utf8 -m zh_lm.generate --text "每当春天来临，" --text "河边有一座小桥，"
python -X utf8 -m zh_lm.generate --method greedy --text "每当春天来临，"
python -X utf8 -m zh_lm.generate --method lookup --text "每当春天来临，"
```

默认跑三候选。想看前文提议有没有改变选词，就对比后两条。第一次会编译 kernel 和录制 CUDA Graph，重复传 `--text` 可以复用同一个进程。每个实例只处理一条请求，别让两条续写同时写它的 KV cache。

[同一开头交替计时](../zh_lm/generate.py)可以在第一条命令里加 `--pairs 5`，会先预热并核对输出。三候选对照上一版双核实现，Lookup 对照逐步 Greedy。

## GPU 推理对照

第一条比较 [Eager 和 CUDA Graph](inference.md)。第二条固定用 CUDA Graph，比较启用[两个手写 kernel](fusion.md)前后的耗时。每组交替跑 5 轮，检查两边的输出。

```bash
python -X utf8 -m zh_lm.cuda_contrast --text "春天到了，河边的柳树" --pairs 5
python -X utf8 -m zh_lm.cuda_contrast --text "春天到了，河边的柳树" --fusion both --pairs 5
```

第二条命令需要 Windows 版 PyTorch 自带的 `nvrtc64_130_0.dll`。

## 从零训练

训练需要支持 BF16 的 CUDA 显卡。下面的命令用自己的语料训练。仓库不含当时的全文、选行清单和训练断点。把 [tokenizer.json](https://huggingface.co/yumiao-dev/Yumiao-0.1B-Base/resolve/937811554c8bc86586af91a3b6ca23ada84d68f8/tokenizer.json) 放到 `assets/`，再把[清洗好的语料](data.md)分别放到 `texts/mini.txt`、`texts/edu.txt`、`texts/sky.txt`。文件用 UTF-8 编码，每行一篇。

多段文章可以改用 `--format jsonl`，三份文件的后缀换成 `.jsonl`，每行像 `{"text":"第一段\n第二段"}` 这样保存。从三份原始 token 流各取前 100 篇，解码后直接把段落写进 TXT 会读出 3,547 篇。用 JSONL 保留换行，三个输出的 token ID 都和原记录逐字节一致。

```bash
python -m zh_lm.data --input texts --format jsonl --output streams --tokenizer assets/tokenizer.json
```

如果上一步已用 JSONL 生成 `streams`，跳过下面第一条 TXT 命令。`--stop-after 3` 让训练在第 3 步暂停。此时三类数据各用了 8 行，每类至少要准备 4,097 个 token。

```bash
python -m zh_lm.data --input texts --output streams --tokenizer assets/tokenizer.json
python -m zh_lm.train --data streams --output checkpoints/base.pt --stop-after 3
```

用 `--resume` 接着跑，已读语料的顺序要保持不变。语料充足时会训到 5 亿次有效预测。

```bash
python -m zh_lm.train --data streams --output checkpoints/base.pt --resume
```

## 续训和加载新权重

续训读取这版训练器保存的 `base.pt` 和其中的 AdamW 状态。研究时的旧断点字段不同，不能直接加载。`M.pt` 是最终平均权重，只用于推理。`extra-texts/` 下放同名的三份新语料，每类至少 1,048,577 个 token。续训结束后，用 `--local-checkpoint` 加载自己的权重。

```bash
python -m zh_lm.data --input extra-texts --output extra-streams --tokenizer assets/tokenizer.json
python -m zh_lm.continuation --parent checkpoints/base.pt --data extra-streams --output checkpoints/continued.pt
python -X utf8 -m zh_lm.inference --local-checkpoint checkpoints/continued.pt --text "每当春天来临，"
```

上面用 `--data` 连续切行。正式续训先筛行，保留原来每行的最后一个标签。对应的入口是 `--rows`，传入小端 uint16 的 NumPy 数组，形状 `[3, 2048, 513]`，按一般中文、教育、网页排列。

```bash
python -m zh_lm.continuation --parent checkpoints/base.pt --rows selected.npy --output checkpoints/selected.pt
```

历史续训启用了确定性算法。这里的训练命令不会自动打开它。新旧代码在相同设置下做过[单步核对](validation.md)，没有从第 1 步到第 123,100 步重跑一遍。
