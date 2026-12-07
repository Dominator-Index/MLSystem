# KV Cache 阅读清单

论文 PDF 与网页 HTML 快照保存在本地。本页及网页教程提供原文链接和原创导读。会议和年份按已核对的版本记录，arXiv 年份不等于正式录用年份。

建议第一轮顺序：P01 → P02 → P03 → P05 → P06 → P07 → P10 → P11。

## 01 · 基础原理

### P01 · NeurIPS2017-Transformer

**Attention Is All You Need**

Q、K、V、因果掩码和多头注意力的基础。这里将它作为架构源头，不宣称它单独发明了推理 KV Cache。

**阅读问题：** 为什么未来 token 不会改变历史位置的表示？

[原文 PDF](https://arxiv.org/pdf/1706.03762) · [归档导读](Papers/01-Foundations/P01-NeurIPS2017-Transformer/README.md) · DynamicKV 参考文献

### P02 · arXiv2019-MQA

**Fast Transformer Decoding: One Write-Head is All You Need**

明确分析增量解码中反复读取 K/V 的带宽成本，并提出共享 KV 头。

**阅读问题：** 减少 KV 头为什么能节省带宽？

[原文 PDF](https://arxiv.org/pdf/1911.02150) · [归档导读](Papers/01-Foundations/P02-arXiv2019-MQA/README.md) · DynamicKV 参考文献

### P03 · EMNLP2023-GQA

**GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints**

理解 MHA 与 MQA 之间的分组折中，以及模型转换需要训练。

**阅读问题：** 显存公式里为什么用 KV 头数而不是 Query 头数？

[原文 PDF](https://aclanthology.org/2023.emnlp-main.298.pdf) · [归档导读](Papers/01-Foundations/P03-EMNLP2023-GQA/README.md) · DynamicKV 参考文献

## 02 · 推理系统

### P04 · NeurIPS2022-FlashAttention

**FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness**

区分 attention 中间矩阵、片上访存优化与跨步持久化 KV Cache。

**阅读问题：** 省下注意力矩阵是否等于不需要 KV Cache？

[原文 PDF](https://arxiv.org/pdf/2205.14135) · [归档导读](Papers/02-Systems/P04-NeurIPS2022-FlashAttention/README.md)

### P05 · SOSP2023-PagedAttention

**Efficient Memory Management for Large Language Model Serving with PagedAttention**

用逻辑块与物理块映射理解 KV 内存碎片、共享与写时复制。

**阅读问题：** 分页怎样减少浪费，而不降低 KV 精度？

[原文 PDF](https://arxiv.org/pdf/2309.06180) · [归档导读](Papers/02-Systems/P05-SOSP2023-PagedAttention/README.md)

## 03 · 量化

### P06 · ICML2024-KIVI

**KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache**

分析 K 与 V 不同的离群值结构，以及 key 按通道、value 按 token 的量化。

**阅读问题：** 为什么 K 和 V 不必采用同一种量化粒度？

[原文 PDF](https://raw.githubusercontent.com/mlresearch/v235/main/assets/liu24bz/liu24bz.pdf) · [归档导读](Papers/03-Quantization/P06-ICML2024-KIVI/README.md) · DynamicKV 参考文献

### P07 · arXiv2024-MiKV

**No Token Left Behind: Reliable KV Cache Compression via Importance-Aware Mixed Precision Quantization**

重要 token 保留较高精度，其余内容低精度保留，比较量化与直接删除。

**阅读问题：** 低精度保留的历史是否比直接淘汰更可恢复？

[原文 PDF](https://arxiv.org/pdf/2402.18096) · [归档导读](Papers/03-Quantization/P07-arXiv2024-MiKV/README.md) · DynamicKV 参考文献

### P08 · NeurIPS2024-KVQuant

**KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization**

从离群值、表示方式和量化位置理解长上下文低比特缓存。

**阅读问题：** 量化误差为什么与 RoPE、通道分布和离群值有关？

[原文 PDF](https://proceedings.neurips.cc/paper_files/paper/2024/file/028fcbcf85435d39a40c4d61b42c99a4-Paper-Conference.pdf) · [归档导读](Papers/03-Quantization/P08-NeurIPS2024-KVQuant/README.md) · DynamicKV 参考文献

### P09 · ICLR2026-ChanMix

**Channel-Aware Mixed-Precision Quantization for Efficient Long-Context Inference**

按通道敏感性重新分配比特，观察分组粒度如何影响精度预算。

**阅读问题：** 所有通道都值得相同的比特预算吗？

[原文 PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/55f5aa8d997a8071d0651e0009ec49a2-Paper-Conference.pdf) · [归档导读](Papers/03-Quantization/P09-ICLR2026-ChanMix/README.md) · DynamicKV 参考文献

### P10 · ICLR2026-PM-KVQ

**PM-KVQ: Progressive Mixed-precision KV Cache Quantization for Long-CoT LLMs**

逐步降低精度，并考虑不同 Transformer block 的敏感性及长上下文校准。

**阅读问题：** 固定低比特与随生成进度降精度有什么区别？

[原文 PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/afb8caec018d3c8f6ef8b81fa52386fe-Paper-Conference.pdf) · [归档导读](Papers/03-Quantization/P10-ICLR2026-PM-KVQ/README.md) · DynamicKV 参考文献

### P11 · ICLR2027-UnderReview-DynamicKV

**DynamicKV: Predictive and Reversible KV-Cache Precision Allocation for Agentic LLM Inference**

预测下一阶段需求与降精度风险，在 GPU 低比特基础表示和主机残差之间可逆调整精度。

**阅读问题：** 恢复精度的信息来自哪里，CPU 容量与传输成本怎么计？

[原文 PDF](https://openreview.net/pdf?id=ReOTai8HD3) · [归档导读](Papers/03-Quantization/P11-ICLR2027-UnderReview-DynamicKV/README.md)

### P12 · arXiv2026-QEvict

**QEvict: Recoverable Quantized KV Eviction for Attention-Drift-Robust Long-Context Decoding**

结合量化、淘汰和注意力漂移，作为可恢复缓存管理的相关工作。

**阅读问题：** 恢复依赖完整副本、残差，还是重新计算？

[原文 PDF](https://arxiv.org/pdf/2608.05326) · [归档导读](Papers/03-Quantization/P12-arXiv2026-QEvict/README.md) · DynamicKV 参考文献

## 04 · 淘汰与压缩

### P13 · NeurIPS2023-H2O

**H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models**

用累计注意力和近期性选择历史 token，建立淘汰策略的基线。

**阅读问题：** 过去重要是否能预测将来重要？

[原文 PDF](https://proceedings.neurips.cc/paper_files/paper/2023/file/6ceefa7b15572587b78ecfcebb2827f8-Paper-Conference.pdf) · [归档导读](Papers/04-Eviction/P13-NeurIPS2023-H2O/README.md) · DynamicKV 参考文献

### P14 · ICLR2024-StreamingLLM

**Efficient Streaming Language Models with Attention Sinks**

保留 attention sinks 和最近窗口，理解稳定流式生成与完整长程记忆的区别。

**阅读问题：** 无限长度的流式处理是否意味着记得全部历史？

[原文 PDF](https://arxiv.org/pdf/2309.17453) · [归档导读](Papers/04-Eviction/P14-ICLR2024-StreamingLLM/README.md) · DynamicKV 参考文献

### P15 · ICLR2024-FastGen

**Model Tells You What to Discard: Adaptive KV Cache Compression for LLMs**

利用不同 attention head 的行为选择缓存策略。

**阅读问题：** 不同头为何不该共享同一保留规则？

[原文 PDF](https://arxiv.org/pdf/2310.01801) · [归档导读](Papers/04-Eviction/P15-ICLR2024-FastGen/README.md) · DynamicKV 参考文献

### P16 · NeurIPS2024-SnapKV

**SnapKV: LLM Knows What You are Looking for Before Generation**

根据 prompt 末端观察窗口选择重要 KV，观察 prefill 压缩。

**阅读问题：** 观察窗口的信息能代表后续所有问题吗？

[原文 PDF](https://proceedings.neurips.cc/paper_files/paper/2024/file/28ab418242603e0f7323e54185d19bde-Paper-Conference.pdf) · [归档导读](Papers/04-Eviction/P16-NeurIPS2024-SnapKV/README.md) · DynamicKV 参考文献

### P17 · arXiv2024-PyramidKV

**PyramidKV: Dynamic KV Cache Compression based on Pyramidal Information Funneling**

将预算分配到不同层，理解跨层信息汇聚。

**阅读问题：** 所有层是否需要保存相同数量的历史 token？

[原文 PDF](https://arxiv.org/pdf/2406.02069) · [归档导读](Papers/04-Eviction/P17-arXiv2024-PyramidKV/README.md) · DynamicKV 参考文献

### P18 · ICLR2026-TRIM-KV

**Cache What Lasts: Token Retention for Memory-Bounded KV Cache in LLMs**

学习创建时的保留分数，并随时间衰减，在容量限制下淘汰。

**阅读问题：** 可学习的保留门与手工 attention 分数有何差别？

[原文 PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/c3887741ee4e655494770be95303383f-Paper-Conference.pdf) · [归档导读](Papers/04-Eviction/P18-ICLR2026-TRIM-KV/README.md) · DynamicKV 参考文献

### P19 · ICLR2026-ThinKV

**ThinKV: Thought-Adaptive KV Cache Compression for Efficient Reasoning Models**

依据 thought 重要性结合量化与淘汰，联系推理轨迹与物理块复用。

**阅读问题：** 混合方法同时改变了哪些显存公式因素？

[原文 PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/b2b502c3629beadda06311386d2c6f73-Paper-Conference.pdf) · [归档导读](Papers/04-Eviction/P19-ICLR2026-ThinKV/README.md) · DynamicKV 参考文献

### P20 · ICLR2026-LookaheadKV

**LookaheadKV: Fast and Accurate KV Cache Eviction by Glimpsing into the Future without Generation**

在 prefill 阶段预测未来需求，作为运行时持续预测的对照。

**阅读问题：** 一次性预测与 DynamicKV 周期性决策有什么不同？

[原文 PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/746222c1871d3fa7a94bdacabc34e26c-Paper-Conference.pdf) · [归档导读](Papers/04-Eviction/P20-ICLR2026-LookaheadKV/README.md) · DynamicKV 参考文献

## 05 · 缓存复用

### P21 · NeurIPS2024-SGLang

**SGLang: Efficient Execution of Structured Language Model Programs**

RadixAttention 将共享前缀组织成树，支持多请求缓存复用。

**阅读问题：** 为什么一样的后缀文本不保证可以直接复用 KV？

[原文 PDF](https://arxiv.org/pdf/2312.07104) · [归档导读](Papers/05-Reuse/P21-NeurIPS2024-SGLang/README.md)

### P22 · NeurIPS2026-Oral-HeMeR

**HeMeR: Heterogeneous Memory Reconciliation for Embodied Agents via Structured KV Reuse**

将结构化记忆内容与 KV 区间关联，研究内容更新和 adapter 切换时的复用条件。

**阅读问题：** 任意片段复用与严格前缀复用的正确性边界在哪里？

[原文 PDF](https://openreview.net/pdf?id=xMqv6BYsZv) · [归档导读](Papers/05-Reuse/P22-NeurIPS2026-Oral-HeMeR/README.md)

## 06 · 网页教程与工程资料

### W01 · How caching works

Hugging Face Docs · [原网页](https://huggingface.co/docs/transformers/main/en/cache_explanation) · [本地导读目录](WebResources/01-Basics/W01-HuggingFace-Cache-Explanation/README.md)

从因果注意力理解缓存为何有效。关注每层 K/V、当前位置和 attention mask。

### W02 · Cache strategies

Hugging Face Docs · [原网页](https://huggingface.co/docs/transformers/main/en/kv_cache) · [本地导读目录](WebResources/01-Basics/W02-HuggingFace-Cache-Strategies/README.md)

对照动态、静态、滑动窗口、量化和 offloaded cache。API 会随版本变化。

### W03 · Understanding and Coding the KV Cache in LLMs from Scratch

Sebastian Raschka · [原网页](https://magazine.sebastianraschka.com/p/coding-the-kv-cache-in-llms) · [本地导读目录](WebResources/01-Basics/W03-Raschka-KV-Cache-From-Scratch/README.md)

适合边读边运行从零实现，重点比较全前缀重算与增量计算。

### W04 · The Illustrated GPT-2

Jay Alammar · [原网页](https://jalammar.github.io/illustrated-gpt2/) · [本地导读目录](WebResources/01-Basics/W04-Jay-Alammar-Illustrated-GPT2/README.md)

用图建立 decoder-only Transformer、Q/K/V 和自回归生成的直觉。

### W05 · Unlocking Longer Generation with Key-Value Cache Quantization

Hugging Face Blog · [原网页](https://huggingface.co/blog/kv-cache-quantization) · [本地导读目录](WebResources/02-Quantization/W05-HuggingFace-KV-Quantization/README.md)

从工程角度理解低比特缓存、残留高精度窗口及性能取舍。其实现细节不等同于 KIVI 原论文。

### W06 · vLLM: Easy, Fast, and Cheap LLM Serving with PagedAttention

vLLM · [原网页](https://vllm.ai/blog/2023-06-20-vllm) · [本地导读目录](WebResources/03-Systems/W06-vLLM-PagedAttention/README.md)

通过物理块与逻辑块理解分页、内存碎片及共享前缀。

### W07 · Automatic Prefix Caching

vLLM Docs · [原网页](https://docs.vllm.ai/en/latest/design/prefix_caching/) · [本地导读目录](WebResources/03-Systems/W07-vLLM-Prefix-Caching/README.md)

阅读前缀块哈希和缓存身份条件。相同文本片段不等于可直接共享隐藏状态。

### W08 · Flash-Decoding for long-context inference

PyTorch · [原网页](https://pytorch.org/blog/flash-decoding/) · [本地导读目录](WebResources/03-Systems/W08-PyTorch-Flash-Decoding/README.md)

区分 prefill 与 decode 的并行性，理解为何训练用 attention 内核不能直接保证解码效率。

### W09 · Fast and Expressive LLM Inference with RadixAttention and SGLang

LMSYS · [原网页](https://www.lmsys.org/blog/2024-01-17-sglang/) · [本地导读目录](WebResources/03-Systems/W09-LMSYS-RadixAttention/README.md)

用请求树理解共享前缀和多轮、多分支程序执行。

### W10 · KV Caching Explained: Optimizing Transformer Inference Efficiency

Hafedh Hichri / HF Community · [原网页](https://huggingface.co/blog/not-lain/kv-caching) · [本地导读目录](WebResources/01-Basics/W10-Hichri-KV-Caching/README.md)

社区入门讲解，可与官方缓存文档交叉阅读。

### W11 · Quantized KV Cache

vLLM Docs · [原网页](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/) · [本地导读目录](WebResources/02-Quantization/W11-vLLM-Quantized-KV/README.md)

工程实践中的缓存 dtype、scale 与硬件支持。使用时以对应 vLLM 版本为准。
