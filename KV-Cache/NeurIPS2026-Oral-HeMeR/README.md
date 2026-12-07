# HeMeR

**HeMeR: Heterogeneous Memory Reconciliation for Embodied Agents via Structured KV Reuse**

- 会议：**NeurIPS 2026，Oral**，已与官方会议目录核对。
- 作者：Saehun Chun, Wonje Choi, Jinwoo Jang, Taeyoon Kwack, Honguk Woo。
- 本地论文：[paper.pdf](paper.pdf)，40 页，包含附录。
- 方向：具身智能、异构记忆、结构化 KV Cache 复用、推理加速。

## 内容概览

具身智能体在连续决策中会更新知识、技能和当前任务状态，但相邻步骤仍然共享大量记忆内容。如果每次都重新计算完整上下文的 KV Cache，就会产生重复计算。

HeMeR 将记忆组织为结构化片段，并跟踪片段对应的 KV 范围。它通过 Chunk-Level KV Reconciliation 处理内容更新和位置变化，通过 Adapter-Stable KV Reconciliation 处理程序性记忆对应的适配器切换，从而复用兼容的缓存并更新受影响部分。论文在 ALFWorld、Habitat 和真实机器人任务上进行评估。这是一份归档概览，具体适用条件和实验设置见原文。

## 来源与校验

- [OpenReview 论文页面](https://openreview.net/forum?id=xMqv6BYsZv)
- [OpenReview PDF](https://openreview.net/pdf?id=xMqv6BYsZv)
- [NeurIPS 官方论文页面](https://neurips.cc/virtual/2026/poster/148497)
- [NeurIPS 官方会议目录](https://neurips.cc/static/virtual/data/neurips-2026-orals-posters.json)，对应记录另存于本地 `neurips_metadata.json`。
- [作者的 arXiv 版本](https://arxiv.org/abs/2611.16487)
- [本次实际下载的原文镜像 PDF](https://pdfs.potentialhedge.com/pdf/7180357d3a5e748bd75e84676c97a31fd73247507f67a9c8c7c5db4b46df789f.pdf)

归档日期：2026-12-07。OpenReview 直接下载遇到浏览器验证，因此使用与同一 OpenReview 记录关联的公开 PDF 镜像。已核对首页标题、作者、会议、PDF 格式和页数，文件 SHA-256 与镜像文件名一致。仓库根目录的 `manifest.jsonl` 和 `download_summary.json` 保存下载记录与校验结果。JSON 元数据按仓库约定仅保留在本地。
