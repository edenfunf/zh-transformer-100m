# 模型选型与训练过程

参数量定在 1 亿左右后，我想验证把模型加深、每层做窄，能不能降低中文预测损失。我参考 [Yumiao Base](https://huggingface.co/yumiao-dev/Yumiao-0.1B-Base) 的 12 层配置，再按 [MobileLLM](https://arxiv.org/abs/2402.14905) 的思路做了一个 23 层版本。两个模型都从随机权重开始，按相同顺序读同一批数据，各跑 288 步。

| 层数 × 隐藏维度 | Seed 314 · BPB ↓ | Seed 2718 · BPB ↓ |
|---|---:|---:|
| 12 层 × 768 | 2.5512 | 2.5462 |
| 23 层 × 576 | 2.5915 | 2.5835 |

两个随机种子下，12 层模型的 BPB 都更低。正式训练我选了 [12 层 × 768](../configs/model.json)，共 100,092,672 个参数。

## 第一个 batch

**Token → Embedding**

[数据加载器](../zh_lm/data.py)每行读 513 个 token，前 512 个作输入，后 512 个作标签。同一份语料的下一行从第 513 个 token 开始，刚好接上。根据 [BPE Tokenizer 的编号](https://huggingface.co/yumiao-dev/Yumiao-0.1B-Base/resolve/937811554c8bc86586af91a3b6ca23ada84d68f8/tokenizer.json)，从 [Embedding](../zh_lm/model.py#L91-L109) 里查出每个 token 对应的 768 维向量，8 行输入经过 Embedding，形状从 `[8, 512]` 变成 `[8, 512, 768]`。

**Attention → MLP**

每层先做 RMSNorm，再一次投影出 Q、K、V。这里不能三等分。[GQA](../zh_lm/model.py) 有 12 个 Q head，K 和 V 各 4 个，每个 head 64 维，1,280 维的输出要按 `768 + 256 + 256` 拆开。

RoPE 只作用于 Q 和 K。每 3 个 Q head 共用一组 K、V。用 `softmax(QKᵀ / √64 + mask)` 对 V 加权求和，因果掩码挡住后文。结果投影回 768 维，加回输入。

MLP 也先做 RMSNorm。SwiGLU 的两个分支各有 2,048 维，算完 `SiLU(gate) × up` 再投回 768 维，加回 MLP 的输入。

**Logits → Loss**

经过 12 层和最后一次 RMSNorm，LM Head 用输入端的 Embedding 矩阵做词表投影。这样省下了 24,576,000 个参数。输出的 logits 形状是 `[8, 512, 32000]`。

第一批有 4,096 个位置，其中 9 个标签是下一篇文章的 BOS。我把它们设为 `-100`，交叉熵只累加剩下的位置，所以这一批的 loss 要除以 **4,087**。

**Backward → Optimizer**

[训练循环](../zh_lm/train.py)在前向计算前清空梯度。算出平均 loss 后，`loss.backward()` 把梯度传回每层。我把全局梯度范数裁剪到 1 以内，再由 AdamW 结合历史一阶矩、二阶矩更新权重。日志里偶尔能看到大于 1 的范数，因为 `clip_grad_norm_` 返回的是裁剪前的值。

## 预训练曲线

我在单张 RTX 5070 上用 BF16 混合精度训练。只计训练计算，平均吞吐量为 46,666 tokens/s。

前 500 步是 warmup，学习率升到 0.0003。之后按累计参与 loss 计算的 token 数做 cosine decay。第 122,332 步有 4,090 个有效标签，我只取前 441 个，正好完成 5 亿次预测，学习率降到 0.00003。

![固定 768 段开发文本，四类文本的平均 BPB 从 2.5464 降到 1.3546。](pretraining.png)

[27 个检查点](checkpoints.csv)都用同一批 768 段开发文本评估，平均 BPB 从 2.5464 降到 1.3546。最后一次评估中，一般中文的 BPB 最低（0.9600），教育文本是 1.2368，新闻最高（1.7900）。

## 续训与最终权重

我从第 122,332 步的 checkpoint 恢复模型和 AdamW，换上[新语料](data.md#续训)，保持学习率 0.00003 再训 768 步。续训时用 document mask 隔开同一行里的文章，最后把第 269 到 768 步的权重等权平均，存成 `M.pt`。预训练和续训合计更新 123,100 次。

[续训对照实验](experiments.md) · [训练代码重构前后的结果对比](validation.md) · [运行命令](running.md)
