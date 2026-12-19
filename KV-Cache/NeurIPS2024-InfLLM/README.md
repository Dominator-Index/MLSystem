# InfLLM · Training-Free Long-Context Extrapolation for LLMs with an Efficient Context Memory

Chaojun Xiao、Pengle Zhang 等 · NeurIPS 2024 · InfLLM 初版

[会议正式版，24 页](NeurIPS2024.pdf) · [NeurIPS 论文集](https://proceedings.neurips.cc/paper_files/paper/2024/hash/d842425e4bf79ba039352da0f658a906-Abstract-Conference.html) · [本地预印本，17 页](paper.pdf) · [arXiv 2402.04617v2](https://arxiv.org/abs/2402.04617v2) · [官方仓库](https://github.com/thunlp/InfLLM) · [本地代码](InfLLM/) · [KV Cache 索引](../README.md)

## 01 滑出窗口的 KV 还能找回来吗？

假设文档开头定义了一个变量，几万 token 之后才再次使用。只保留最近的局部窗口会丢失定义，读取全部历史又会让每步注意力的开销随序列增长。InfLLM 保留开头的一小段和最近的局部窗口，把中间移出的 KV 按连续位置组成记忆块。当前 Query 可以检索这些块，无需额外训练模型。

## 02 先选代表，再检索整块

**写入时**，对第 $m$ 个 token，论文用其 Key 与后续局部窗口中 Query 的平均点积来衡量代表性。设窗口长度为 $L$，则

$$
r_m=\frac{1}{L}\sum_{j=1}^{L}q_{m+j}^{\top}k_m.
$$

等到该 token 滑出局部窗口，参与打分的后续 Query 已经出现。每个块保留得分最高的几个 token 作为检索代表。

**读取时**，当前 Query 根据代表 Key 给历史块打分。选中后，整块 KV 都参与注意力。这使得块内没有被选作代表的细节也有机会被读到，代价是漏选一个块会同时遗漏其中所有信息。

正文的一组配置使用 128 个 token 一块、每块 4 个代表和 4K 局部窗口。Llama-3 选择 32 个历史块，因而可额外读取 4096 个历史 token。4 个代表只决定如何找块，并不把 128 份 KV 压缩成 4 份。

## 03 GPU 和 CPU 分别保存什么？

完整历史块主要保存在 CPU 内存，GPU 保存检索所需的代表和近期用到的块。相邻步骤常访问相同的历史，因此 GPU 端用最近最少使用策略（LRU）管理块缓存。一次检索命中可省去 CPU 到 GPU 的搬运。复现时要分开测选块耗时、缓存未命中率、传输字节数和端到端延迟。总历史 KV 仍会随上下文增长。

## 04 与 InfLLM-V2 的区别

| 维度 | InfLLM · NeurIPS 2024 | [InfLLM-V2 · ICLR 2026](../ICLR2026-InfLLM-V2/README.md) |
|---|---|---|
| 研究问题 | 如何让现有短上下文模型找回远处信息 | 如何从短序列稠密训练过渡到长序列稀疏训练 |
| 选择依据 | 利用历史局部 Query 选出代表 Key，再按当前 Query 检索 | 池化 Key，用当前 Query 打分并在 GQA 组内聚合 |
| 训练要求 | 可直接用于现有模型 | 复用稠密参数，进行长上下文适配训练 |
| 系统重点 | CPU 历史记忆与 GPU 块缓存 | 高效选块与块稀疏注意力算子 |

## 05 代码阅读顺序

1. [仓库说明](InfLLM/README.md) 和 [配置](InfLLM/config/) 给出模型与推理入口。
2. [inf_llm.py](InfLLM/inf_llm/attention/inf_llm.py) 展示注意力如何调用上下文管理器。
3. [context_manager.py](InfLLM/inf_llm/attention/context_manager.py) 中的 ContextManager 和 calc_block_topk 负责管理历史块与选择候选块。
