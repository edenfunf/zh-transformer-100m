# 评测数据和计分方法

七个基座都在本地用 FP32 运行，各用自己的 Tokenizer。公开题统一用 zero-shot，题干、选项和计分规则相同，不加聊天模板。我在选定权重后统一复测。开发时看过部分题目和文本，下面按用途分开列。

![按实际加载的参数量排列的七个基座。](figures/table-1.png)

共享参数只计一次。训练量按对应版本的公开记录填写，没查到的用“—”表示。

<details>
<summary>对照权重和训练量来源</summary>

[Yumiao Base](https://huggingface.co/yumiao-dev/Yumiao-0.1B-Base/tree/937811554c8bc86586af91a3b6ca23ada84d68f8)（[训练报告](https://github.com/yumiao-dev/yumiao-0.1b/blob/b660fcd377c47be5a8e6502c0fb468bf39a2ef35/docs/训练报告.md#L30-L95)） ·
[MiniMind2 Base](https://huggingface.co/jingyaogong/MiniMind2-Pytorch/tree/5a8310e48041044afb85ebee03edf133916f1851)（`pretrain_768.pth`） ·
[GPT-2](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e) ·
[闻仲 GPT-2](https://huggingface.co/IDEA-CCNL/Wenzhong-GPT2-110M/tree/2d61cfe8803b5281f361f2dbda67ad169fed32da) ·
[OPT-125M](https://huggingface.co/facebook/opt-125m/tree/27dcfa74d334bc871f3234de431e71c6eeba5dd6) ·
[SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2)（[训练报告](https://arxiv.org/pdf/2502.02737#page=9)）

</details>

## 中文预测损失

一般中文、教育和网页来自[训练时用的三个数据源](../docs/data.md)，新闻来自 [IndustryCorpus](https://huggingface.co/datasets/BAAI/IndustryCorpus)。

我用训练、原开发集和试跑的语料查重，规范化后连续 40 字相同就剔除。1,536 段候选中排除了 199 段，最后从四类里各取 256 段，每段保留前 160 个字符。

同一句话，各家 Tokenizer 切出的 token 数不同。我按原文的 UTF-8 字节数统一计分。

`BPB = 总负对数似然 ÷ ln(2) ÷ 原文字节数`

每类分两批，每批 128 段。先算每批的 BPB，再对八批等权平均。训练曲线另用 768 段开发文本。

选平均权重时，我参考了这 1,024 段的 BPB。后来比较权重的 288 个开头和做盲评的 144 个开头都取自这批文章，两组互不重叠。144 个开头和此前用过的 1,212 个开头也按连续 40 字做过查重。做续写时第一次用了这些开头，原文的 BPB 已经看过了。

## 公开基准

| 任务 | 题数 | 计分方式 |
|---|---:|---|
| [C³](https://aclanthology.org/2020.tacl-1.10/) | 3,219 | 选项正文的平均 token loss |
| [Belebele 简中](https://aclanthology.org/2024.acl-long.44/) | 900 | 同 C³ |
| [XWinograd 中文](https://huggingface.co/datasets/Muennighoff/xwinograd) | 504 | 代入指代对象后，同一段后文的总对数似然 |
| [XCOPA 中文](https://aclanthology.org/2020.emnlp-main.185/) | 500 | 两个续句的总对数似然 |
| [C-Eval](https://github.com/hkust-nlp/ceval) | 1,346 | 选项字母的概率，按题平均 |
| [PIQA 英文](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/piqa/piqa.yaml) | 1,838 | 两种做法的总对数似然 |

C³ 验证集有 3,816 题，取[七个模型都能完整输入的 3,219 题](data/coverage.json)。Belebele 保留全部 900 题。

两项阅读题都选平均 loss 最低的答案。与最低值相差不超过 0.00001 的选项平分这一题。另算按字节平均和总 loss 两种分数，检查答案长度的影响。

XWinograd 是我定下权重后才加的，主表保留全部 504 题。有两题和我的训练语料局部重合（连续 12 个 token）。只去掉这两题，我的模型从 295/504（58.53%）变成 295/502（58.76%），Yumiao Base 从 329/504（65.28%）变成 327/502（65.14%）。[分项成绩](data/scores.csv)里的 `xw_clean` 还去掉了 7 道选项相同的题。

输入格式的影响更大。去掉分隔空格，分段编码再拼接，两边在完整题集上就从答对 295 和 329 题变成 305 和 313 题。

## 等长换文的配对方法

看过 C³ 的成绩后，我用同一批题做了[换文对照](README.md#等长换文对照)。我把对话和混合文本分开，再按文章的 token 数分组。组内打乱后两两互换，落单的文章不参与。最后有 1,164 对文章、2,737 道题。换文前后，问题和选项的 token 及其位置完全相同。

我先重跑了原文，两款模型每道题的得分都和主表一致。下表算的是换回原文后净多答对的题数。第一轮跑完，我固定题目和文章，只换配对，又测了两次。

| 配对种子 | 我们的模型 | Yumiao Base | 增益差（我们减去 Yumiao，百分点） |
|---|---:|---:|---:|
| 20261220 | +188 | +292 | −3.80 |
| 20261221 | +199 | +287 | −3.22 |
| 20261222 | +198 | +290 | −3.36 |

同一篇文章可能有多道题，两篇文章又互相替换。我按[文章对](data/c3-pairs.csv)做 paired bootstrap，每次把一对里的题一起抽取。第一轮重采样 20,000 次，增益差的 95% 区间为 **−5.65 到 −1.97 个百分点**。后两轮只检查结果对配对方式是否敏感，题数仍是 2,737。

## 换问句的配对方法

这是看到去问句得分后加的检查。我从上面 2,737 题里每篇取题号最小的一题，按文章类型和问句 token 数分组。组内按题号排序后用种子 20261220 打乱，相邻两题交换问句。跳过落单、问句没变或分词边界不一致的情况，留下 999 对。原问沿用前面的重测，另抽 32 题核对，两款模型得分都对上了。

[换问句记录](data/c3-questions.csv)里，`other` 是换问句，`without` 是去问句，`changed` 表示换问句后是否改选。原问减换问的增益按整对重采样 20,000 次。我们减去 Yumiao 的增益差为 −2.35 个百分点，描述性 95% 区间为 [−4.45, −0.30]。去问句会缩短输入，单独列出作参考。

## 续写盲评

四类中文各取 36 个开头，每题四篇续文。我隐去模型名，分别打乱两次。每种方法在每类的四个位置各出现 9 次。我做了两轮 AI 盲评，搭配人工抽检。下表是两轮自动评分都通过的篇数，作为续写质量的辅助参考。[逐轮结果与复评提示词](review-protocol.md)

<details>
<summary>实验前写下的评分规则</summary>

续文要接得上前文，读得懂，有新内容。出现明显语病、循环、跑题或实体矛盾就不通过。只因长度限制被截断不扣分。空白或只有无意义残句记为不通过。四篇可以全过或全不过。同一题里文字完全相同却判定不同，按该轮较低的判定处理。这次没有出现这种冲突。

</details>

| 144 个开头 | 通过篇数 | 通过率差值的 97.5% 区间 |
|---|---:|---:|
| 最终权重，Greedy 换成 Contrastive Search | 11 → 34 | +6.94 到 +25.00 个百分点 |
| 同用 Contrastive Search，预训练权重换成续训后的 SWA 权重 | 28 → 34 | −5.56 到 +13.89 个百分点 |

我按四类文本分别重采样 20,000 次，同一个开头的续文一起抽。预先选了两项比较，各取 97.5% 区间。只换权重时，区间跨过零。

我又把[两轮的原始票](data/judge-votes.csv)分开算了一次。即使把通过条件放宽到任一轮通过，换解码方式的方向也没变。

| 最终权重，144 个开头 | 第一轮 | 第二轮 | 两轮都通过 | 至少一轮通过 | 两轮判断相同 |
|---|---:|---:|---:|---:|---:|
| Greedy | 15 | 11 | 11 | 15 | 140 |
| Contrastive Search | 44 | 37 | 34 | 47 | 131 |

131 次一致里有 97 次是两轮都没通过。一致率只能说明两轮判定有多接近。我保留了评分规则和逐篇判定，没留下评审模型的具体版本和完整提示词。

盲评看完整续文。后来查重复时，我只看新生成的部分，把同一开头的两篇续文截到较短那篇的长度，保留标点和空白。连续 8 个字符出现两次且互不重叠，就记为一次重复。两对不足 16 个字符，按这个规则检不出重复。[逐篇记录](data/generation-pairs.csv)的最后两列只看前 32 个字符，长度不够就留空。

## 分数复算

[计分脚本](data/verify.py)从 22,272 条匿名记录重算七个模型的 126 个分数。`SWA` 代表我们的最终权重。[分项区间](data/task-intervals.csv)和[模型差值](data/differences.csv)按文章或题组配对重采样 20,000 次，差值用我们的模型减去对照。

[对照脚本](data/verify_controls.py)用逐题得分、盲评结果和重复标记复算换文、换问句和续写对照。仓库里没有收录题目和续文全文。

[模型配置](data/models.csv) · [续写记录](data/generation.csv) · [运行命令](../docs/running.md#测试与分数复算)
