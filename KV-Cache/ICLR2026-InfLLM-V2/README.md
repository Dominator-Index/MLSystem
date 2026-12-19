# InfLLM-V2 · Dense-Sparse Switchable Attention for Seamless Short-to-Long Adaptation

Weilin Zhao 等 · ICLR 2026

[正式版 PDF](paper.pdf) · [ICLR 论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/716e60181e1782f5bd0a629033f85310-Abstract-Conference.html) · [OpenReview](https://openreview.net/forum?id=ZzF9V0H6Vi) · [arXiv](https://arxiv.org/abs/2509.24663) · [官方代码](https://github.com/OpenBMB/infllmv2_cuda_impl) · [本地代码](infllmv2_cuda_impl/) · [索引](../README.md)

## 01 为什么需要稠密与稀疏切换？

短序列中，给历史块打分、选块、组织索引都有固定成本，直接运行稠密注意力可能更快。长序列中，每个 Query 都读取全部历史 KV 的成本越来越高，此时减少访问才更划算。另一个问题是训练衔接。如果长上下文阶段引入新的选择器参数，短序列预训练可能没有训练过这些参数。

InfLLM-V2 复用稠密注意力的参数，短序列使用稠密计算，长序列切换到块稀疏计算。选择器使用无新增可学习参数的池化和聚合操作。模型仍要经过长上下文适配训练。

## 02 一次稀疏注意力怎样访问 KV？

1. **摘要**。对连续 Key 窗口做均值池化。论文的一组配置使用宽度 32、步长 16，因此相邻摘要共享一半输入。
2. **选块**。用当前 Query 对摘要打分，同一 GQA 组内汇总各个 Query Head 的分数，再用最大池化把局部高分映射到候选块。组内共享选择结果。
3. **计算**。选出 Top-k 块后，读取块内原始 KV 计算细粒度注意力。摘要用于定位，块内 token 仍保留各自的 Key 和 Value。

这解释了为什么本文适合归入 KV Cache 的访问优化。下一次 Query 可能选择不同的块，因此减少当次读取量并不自动减少完整缓存的驻留容量。

## 03 如何解读结果？

摘要报告相对稠密注意力约 4 倍加速，长上下文理解和思维链推理分别保留稠密基线表现的 98.1% 和 99.7%。这些是相对保留比例。复现时需区分注意力模块耗时、端到端吞吐和 KV 显存，分别报告序列长度、块预算与硬件。

## 04 代码怎么读？

- [官方说明](infllmv2_cuda_impl/README.md) 给出两个计算阶段和接口。仓库主要提供 CUDA 算子，Top-k 选择由调用方执行。
- [Key 压缩](infllmv2_cuda_impl/infllm_v2/compress_k.py) 与 [最大池化](infllmv2_cuda_impl/infllm_v2/max_pooling_1d.py) 对应候选块打分流程。
- [稀疏注意力接口](infllmv2_cuda_impl/infllm_v2/infllmv2_sparse_attention.py) 和 [测试用例](infllmv2_cuda_impl/tests/) 对应实际计算。

## 05 与其他稀疏访问方法的关系

[InfLLM 初版](../NeurIPS2024-InfLLM/README.md) 通过代表 Key 检索已滑出局部窗口的 KV 块，可直接用于现有模型。V2 关注稠密与块稀疏计算之间的切换和训练适配。

InfLLM-V2 用当前层的 Query 决定读哪些块。[SparDA](../NeurIPS2026-SparDA/README.md) 将选块提前一层，让 CPU 到 GPU 的搬运更早开始。[AsyncSpade](../ICML2026-AsyncSpade/README.md) 则沿时间轴预测下一步 Query，让 token 筛选与当前步前向重叠。
