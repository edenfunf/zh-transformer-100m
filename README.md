# 从零训练一个 1 亿参数的中文 Transformer

我在一张 RTX 5070 上训练了一个中文续写模型。架构参考 [Yumiao Base](https://huggingface.co/yumiao-dev/Yumiao-0.1B-Base)，Embedding 和各层权重都从随机值开始训练。

## 1. 模型训练

<picture>
  <source media="(max-width: 767px)" srcset="docs/pipeline-mobile.svg">
  <img src="docs/pipeline.svg" alt="图 1　语料处理、BPE 分词、预训练、续训和权重平均">
</picture>

<picture>
  <source media="(max-width: 767px)" srcset="docs/architecture-mobile.svg">
  <img src="docs/architecture.svg" alt="图 2　BPE Tokenizer 将输入文本转为 token ID，交给 12 层 Decoder-only Transformer。模型共 100.1M 参数。">
</picture>

<div align="center">

[训练记录](docs/training.md) · [语料](docs/data.md) · [对照实验](docs/experiments.md) · [model.py](zh_lm/model.py) · [train.py](zh_lm/train.py)

</div>

## 2. 遇到的真实问题

- [续训时连对照组也退步了](docs/debugging.md#续训时连对照组也退步了)　我从同一断点换了三种数据顺序。每组首步梯度都对得上，重置 AdamW 后的更新量却是保留状态时的 4.36 到 4.43 倍。
- [按原顺序重跑，分数却变了](docs/debugging.md#按原顺序重跑分数却变了)　我把差异定位到 `backward()`，用确定性计算重做了对照。到第 11,000 步，三种重排的平均 BPB 都更低，但一般中文都退步了，所以我保留了原来的预训练顺序。
- [我写的测试通过了，训练结果却对不上](docs/debugging.md#我写的测试通过了训练结果却对不上)　测试两边都加了 `.float()`，刚好漏掉了训练时的写法。

## 3. Inference Optimization

我给模型同一个开头「每当春天来临，」，只换了解码方式。

| 解码方式 | 模型续写的第一句 |
|---|---|
| Greedy | 人们都会想起春天，因为春天是万物复苏的季节，也是万物复苏的季节。 |
| Contrastive Search | 万物复苏，春暖花开，人们开始新的开始。 |

「开始新的开始」读着还是有点绕。我又拿 [144 个开头](evaluation/methods.md#续写盲评)做了对照。把同一题的两篇续文截到一样长后，出现连续 8 字重复的从 120 篇降到 21 篇。我就把 **Contrastive Search** 设成了默认解码方式。

每步要试三个候选，三个候选都要乘同一张权重矩阵。我在 [fast.cu](zh_lm/fast.cu) 里让一组线程只读一次权重，同时算出三个点积。加上预填和归一化的改动，**192 条续写的中位耗时从 56.23 ms 降到 40.75 ms**。

跟开源引擎比时，我让两边都逐步做 Greedy 解码。同一份 FP32 权重，单卡预热后每次跑一条，192 条的中位耗时是 **31.48 ms**，llama.cpp 是 **39.82 ms**。我也[单独测了 Flash Attention Auto](docs/performance.md#2-换成不同的开头让模型自己选词)。

![单张 RTX 5070 上的固定输入、贪心解码和三候选续写耗时](docs/performance/latency.png)

[瓶颈定位](docs/inference.md) · [CUDA kernel 对照实验](docs/fusion.md) · [推理耗时与计时方法](docs/performance.md) · [GPU 续写](docs/running.md#gpu-续写)

## 基准比较

我让七个模型预测同样的 1,024 段中文。按每字节平均比特数（BPB，越低越好）算，我的模型是 **1.3463**，排第二，和闻仲 GPT-2 很接近。选权重时我也看过这批分数，所以这里按[开发集](evaluation/methods.md#中文预测损失)比较。

![七个基座的平均 BPB。橙色为我们的模型，误差线为 95% 区间。](evaluation/figures/figure-1.png)

公开基准里，我主要和架构相同的 Yumiao Base 比。两边用同一批题、同一种计分方式。部分题在开发时用过，[XWinograd](evaluation/methods.md#公开基准) 是定下权重后加的。

| Zero-shot | 我的模型 | Yumiao Base |
|---|---:|---:|
| C³ | 35.23% | 40.57% |
| Belebele | 29.39% | 29.11% |
| XWinograd | 58.53% | 65.28% |
| XCOPA | 49.80% | 55.20% |
| C-Eval | 22.36% | 23.63% |

[七个模型的分项成绩与续写样例](evaluation/README.md) · [计分方法](evaluation/methods.md) · [盲评记录与复评提示词](evaluation/review-protocol.md) · [运行与测试](docs/running.md)

## 总结

和 Yumiao Base 比，我的模型在一般中文和教育文本上的[预测损失](evaluation/README.md#中文预测损失)更低，在网页和新闻上更高。阅读理解方面，我做了[等长换文](evaluation/README.md#等长换文对照)和[等长换问句](evaluation/README.md#等长换问句对照)两组对照。换回原问后，我的模型在 1,998 道题里有 385 题改选，却只净多答对 3 题。

**我最满意的是自己写的 CUDA kernel。** 读一次权重就能算三个候选。加上预填和归一化的改动，192 条续写的中位耗时从 56.23 ms 降到 40.75 ms。固定输入时，我的实现也比 llama.cpp 和 Transformers 快。

**我最不满意的是新闻续写。** 这次用[两轮 AI 盲评搭配人工抽检](evaluation/review-protocol.md)。同用 Contrastive Search，144 篇续文里，我的模型有 34 篇通过两轮自动评分，Yumiao Base 有 45 篇。单看 36 篇新闻，两边各通过了 3 篇和 12 篇。没通过的 33 篇里，有 25 篇没检出连续 8 字重复。[其中一篇](evaluation/README.md#同一句里先写病逝又写康复)先写“已经病逝”，同一句又写“希望能早日康复”。

考核结束后，我依然会继续优化这个模型，争取在中文阅读理解和续写上超越参数量相近的开源模型。定版后，我会把模型权重也开源。
