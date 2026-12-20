# 从 Attention 到三行矩阵投影

用上 [CUDA Graph](inference.md) 后，我用 PyTorch Profiler 看了连续 8 步。SwiGLU 的激活和乘法加起来只占 GPU 活动时间的 1.38%。Attention 占 27.29%，RoPE 和写入 KV cache 占 9.63%。我选了后两处，各写了一个 CUDA kernel。

## 两个 kernel 的实现

**RoPE 和缓存写入。** 我参考了 [FlashInfer](https://docs.flashinfer.ai/generated/flashinfer.rope.rope_quantize_fp8_append_paged_kv_cache.html) 的做法，直接读取 QKV 投影结果，旋转 Q、K 后把 K、V 写入缓存。原来每层要做 12 次 GPU 操作，现在一次完成。

**三候选 Attention。** 原版会把 4 个 KV head 展开成 12 个，再把预留的 323 格全部交给 PyTorch 的 SDPA。读完 [FlashAttention](https://arxiv.org/abs/2205.14135) 和 [FlashInfer 的实现](https://github.com/flashinfer-ai/flashinfer/blob/main/include/flashinfer/attention/decode.cuh)，我发现这里的上下文够短，整行分数放得进共享内存。

[我的实现](../zh_lm/decode.cu)给每个候选的每个 Q head 分一个线程块，一共 3 × 12 = 36 个。每个块直接读对应的 KV head，只算已有的前文和当前候选。

## 单独启用 vs 同时启用

这轮换了 24 个开头，我重新测了原版 CUDA Graph。四组都用最终权重和 FP32，轮换顺序，每条跑两轮，只计预热后的耗时。

| RTX 5070 | 每步 GPU 活动数 | 单条耗时中位数 | 配对加速比 |
|---|---:|---:|---:|
| 原版 CUDA Graph | 428 | 83.36 ms | 1.000× |
| 只改 RoPE 和缓存写入 | 296 | 75.46 ms | 1.093× |
| 只改 Attention | 344 | 60.77 ms | 1.367× |
| 两处一起改 | 212 | **53.90 ms** | **1.546×** |

这里和上一轮测 CUDA Graph 用的开头不同，不能把两个加速比相乘。每条先对两轮耗时取平均，再取 24 条的中位数。加速比按开头配对计算。

我后来又用相同的 24 个开头测了[原生 GQA](performance/native.csv)。固定手写 RoPE，原生 GQA 需要 89.09 ms，手写 Attention 需要 78.74 ms，配对加速比为 1.146 倍。双核版在这次复测里也比上表的 53.90 ms 慢，跨轮耗时波动很大，所以我只在同一轮内比较。

[192 条续写](fusion-checks.csv)共 7,859 次决策，三个版本的候选顺序、选词和最终文字都和原版一致。这批续写的 logits 最大绝对差为 0.00002384。

## 跳过 KV cache 里的空位后，12 条续写都更快了

我把几项开销逐个加回 Attention kernel，每次只改一处。

| 单独省去的工作 | 加速比 | 95% 区间 |
|---|---:|---:|
| 把 KV head 从 4 个展开到 12 个 | 1.011× | 0.999–1.025 |
| 遍历缓存空位 | **1.089×** | 1.078–1.094 |
| 把中间结果写回显存，再启动第二个 kernel | 1.002× | 0.992–1.018 |

[这三组对照](fusion-controls.csv)里，跳过空位的加速比是 1.089 倍。单看两个 kernel 合成一个，差距很小。原版到新版的 1.367 倍还包含线程分工等变化，不能全算在融合上。

## 三行共用一次权重读取

前面这两个核只动了 Attention。后来我又看了各层的矩阵投影。三个候选分别和同一行权重做点积，能不能把权重读进来一次，算出三个结果？

我在 [fast.cu](../zh_lm/fast.cu) 里让相邻线程连续读四个 FP32 数，各自保留三份累加值。具体用几个 warp 分担一行，我按 [五种矩阵形状](../zh_lm/engine.py) 分开测过。单独测一个小矩阵容易反复命中 L2，我把每组权重铺到超过 L2 容量才计时。

| 投影实验 | PyTorch | 手写核 |
|---|---:|---:|
| 三行 Attention 输出投影 | 261.24 μs | 178.13 μs |
| 三行 MLP down | 211.22 μs | 136.74 μs |
| 单行词表投影 | 158.30 μs | 157.49 μs |

表里是[每组矩阵的总时间](performance/stages.csv)，不能把各行相加当作一层的耗时。词表投影几乎没变，收益主要出在别的矩阵上。

我也试了把残差和下一次 RMSNorm 放到一起，只改这一处，单步解码 32 次从 33.10 到 32.28 ms。再合并 SiLU 和乘法，降到 31.45 ms。Prefill 的 6 种长度也单独测过，旋转、KV 写入和给 SDPA 展开 K/V 一次完成，再加上归一化和激活的调整，预填加速约 1.07 到 1.18 倍。

<details>
<summary>Roofline 分析 · 每步读一遍权重的成本</summary>

假设每步把线性层和词表投影的 FP32 权重各读一次，约 400 MB。本机[实测复制带宽](performance/roofline.csv)为 570.42 GB/s，FP32 矩阵乘为 23.03 TFLOP/s。按这个带宽，读完权重约需 0.70 ms。当时的双核版三候选解码实测 1.10 ms，折算的有效带宽约为复制带宽的 63.6%。

![三候选解码的估计计算强度为 1.25 FLOP/B。](performance/roofline.png)

驱动没有开放显存流量计数器。这个 [Roofline 估算](https://amcr.lbl.gov/departments/computer-science-department/ppan/roofline-performance-model/empirical-roofline-tool-ert/)依赖每步读取一次权重的假设，不能直接当作 DRAM 利用率。

</details>

[新版整体对照](performance.md) · [四组计时](fusion.csv) · [原生 GQA 对照](performance/native.csv) · [边界测试](../tests/test_fusion.py) · [运行命令](running.md#gpu-推理对照)
