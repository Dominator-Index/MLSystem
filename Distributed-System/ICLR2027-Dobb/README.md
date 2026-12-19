# Dobb · Shard-Local Preconditioning in Block-Diagonal Eigenbases

Shi-Yuk Fong、Shuhua Yu、Jiawei Zhang · arXiv 2610.39412v1 · 2026-10-29

[本地论文](paper.pdf) · [arXiv](https://arxiv.org/abs/2610.39412v1) · [阅读笔记](01-Dobb-Shard-Local-Preconditioning.md) · [分类索引](../README.md)

目录按指定名称 ICLR2027-Dobb 归档。截至 2026-12-18，本次核对的 arXiv 页面与 PDF 未提供可确认的 ICLR 2027 录用信息。

Dobb 面向 TP/FSDP 下的矩阵优化器。它按参数分片边界划分输入激活的二阶矩，在每块完整特征基中对动量做符号归一化，然后重构更新。本文的核心是优化器与分片方式的协同设计。归档 PDF 已通过格式、页数与标题检查。本次未找到明确的作者代码入口。
