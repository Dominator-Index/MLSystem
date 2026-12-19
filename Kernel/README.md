# Kernel · 推理内核优化

| 论文 | 研究问题 | 原文 |
|---|---|---|
| [KACoBench](arXiv2026-KACoBench/README.md) · arXiv 2026 v2 | 允许修改算法时，如何评估加速是否满足质量要求？ | [PDF](arXiv2026-KACoBench/paper.pdf) |
| [QiMeng-MegaKernel](NeurIPS2026-QiMeng-MegaKernel/README.md) · NeurIPS 2026 Poster | 如何自动融合多个算子，减少逐 token 解码的执行开销？ | [PDF](NeurIPS2026-QiMeng-MegaKernel/paper.pdf) |

两篇可以对照阅读。KACoBench 定义哪些改动可以接受，QiMeng 展示如何生成并检查融合代码。前者的综合分数和后者在特定硬件上的加速比不能直接比较。
