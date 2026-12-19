# Towards Efficient Large Language Model Serving: A Survey on System-Aware KV Cache Optimization

- 会议：**ACL 2026 Findings**，正式发表，页码 38450–38476。
- 作者：Jiantong Jiang、Peiyu Yang、Rui Zhang、Feng Liu。
- [论文 PDF](paper.pdf) · [ACL Anthology](https://aclanthology.org/2026.findings-acl.1916/) · [arXiv](https://arxiv.org/abs/2607.08057)
- [配套资料仓库](https://github.com/jjiantong/Awesome-KV-Cache-Optimization) · [本地仓库](../Awesome-KV-Cache-Optimization/README.md)

## 01 这篇综述研究什么

文章从 LLM 在线推理系统出发，整理围绕 KV Cache 的优化：除了缓存占多少显存，还关注它何时被访问或计算、放在哪里、如何迁移，以及采用怎样的表示与保留策略。作者把研究范围称为 system-aware KV infrastructure for serving LLMs，简称 sKis。

## 02 三个分类维度

| 维度 | 核心问题 | 配套仓库的分类 |
|---|---|---|
| 时间：执行与调度 | KV 何时计算、访问？哪些操作能重叠？ | KV 调度、流水与重叠、硬件感知执行 |
| 空间：放置与迁移 | KV 放在哪一级存储、哪个设备？如何搬运？ | 存储层级编排、计算设备间编排 |
| 结构：表示与保留 | KV 如何表示？保留哪些内容？ | KV 压缩、KV 保留管理 |

这套分类适合作为阅读入口：量化主要改变表示，淘汰主要改变保留集合，卸载主要改变存储位置，而预取与通信重叠还涉及时间安排。同一方法可以同时涉及多个维度。

## 03 怎么使用这份资料

先用综述建立系统分类，再到配套仓库查找各类方法。阅读单篇方法时，记录它改变了哪种系统行为、改善什么指标，以及是否增加了其他资源的开销。论文还讨论了不同行为的联合设计关系，以及行为与系统目标之间的联系。

配套 GitHub 仓库是持续更新的论文、工具、模拟器和基准资料集。它不等同于一套可直接运行的统一 KV 优化实现。配套仓库通过 Git submodule 管理，主仓库记录其地址和固定提交版本。

在 MLSystem 仓库根目录执行以下命令，即可拉取归档对应的版本：

```bash
git submodule update --init KV-Cache/Awesome-KV-Cache-Optimization
```

## 04 来源与归档

会议、作者和出版信息依据 ACL Anthology 正式记录；分类说明依据论文摘要与配套仓库 README。本说明是归档导读，未逐篇核验综述所引用方法的实验结论。

归档日期：2026-12-19。PDF 来自 ACL Anthology，已通过 PDF 格式与标题校验，随本目录提交到 Git。
