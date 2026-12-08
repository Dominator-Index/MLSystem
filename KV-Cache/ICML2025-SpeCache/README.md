# SpeCache · ICML 2025

**SpeCache: Speculative Key-Value Caching for Efficient Generation of LLMs**

- 作者：Shibo Jie, Yehui Tang, Kai Han, Zhi-Hong Deng, Jing Han。
- 会议：ICML 2025，Poster。PMLR 267，27917–27928。
- 分类：KV Cache 量化、CPU offloading、投机预取、混合精度。
- 本地正式会议版：当前目录的 `paper.pdf`，12 页。
- [PMLR 正式页面](https://proceedings.mlr.press/v267/jie25a.html) · [正式版 PDF](https://raw.githubusercontent.com/mlresearch/v267/main/assets/jie25a/jie25a.pdf) · [ICML Poster 页面](https://icml.cc/virtual/2025/poster/45386)
- [用户提供的 arXiv PDF](https://arxiv.org/pdf/2503.16163) · [arXiv 摘要与版本](https://arxiv.org/abs/2503.16163)
- [用户提供的 OpenReview PDF](https://openreview.net/pdf?id=PQIrsaIQdn) · [OpenReview 记录](https://openreview.net/forum?id=PQIrsaIQdn)

两个用户链接对应同一篇论文。这里以正式会议版作为唯一主 PDF，保留 arXiv 与 OpenReview 入口。ICML 官方 Poster 页面链接到上述 OpenReview 记录，PMLR 页面确认标题、作者与会议卷页。

## 01 方法概览

SpeCache 在 GPU 保留完整历史的低精度 KV 副本，在 CPU 保存原始 16-bit KV。每步并行处理输出 token 与 speculative token，利用后者估计下一步需要的 Top-k KV，提前加载其高精度版本。Attention 使用选中位置的高精度 KV 与其余位置的低精度 KV。重点见论文 §3.3、Figure 3 与 Algorithm 1。[原文](https://arxiv.org/html/2503.16163v1)

## 02 与 Speculative KV 草案的关系

这是“低比特常驻 + 主机高精度副本 + 按需加载”的直接相关工作。SpeCache 重点研究提前一步预取，你提出的“当前步发现风险后暂停、补算”需要进一步比较触发可靠性、局部修复和等待成本。已补入 [Speculative KV 草案](../Speculative-KV/README.md)。

建议带着以下问题阅读和设计对照实验。

1. 下一步预取发生遗漏时，当前步检查器能否以较低代价补救？
2. 同一显存预算下，预取数量、残差缓存大小与质量怎样变化？
3. 用区域级恢复替代 token 级加载，能减少多少调度开销，又增加多少无效传输？
4. 报告固定 batch 延迟与最大可用 batch 吞吐时，结论是否一致？

## 03 归档校验

归档日期：2026-12-08。OpenReview 直接访问出现浏览器验证，因此下载 PMLR 正式页面提供的原生 PDF。

| 项目 | 结果 |
|---|---|
| 分类 / 论文记录 / 论文目录 | 1 / 1 / 1 |
| 原生 PDF / 网页打印 PDF | 1 / 0 |
| 有效 PDF / 失败项 | 1 / 0 |
| 页数 | 12 |
| 大小 | 1,472,814 bytes，约 1.40 MiB |
| SHA-256 | `dce66c8b84578ac2787c86b402d1da64afbfb27676e108a7affd2ae0c76df183` |
| 检查 | PDF 标识、pdfinfo、首页标题与会议标注通过，无临时下载文件 |

本地机器记录为 `manifest.jsonl` 和 `download_summary.json`。PDF 与 JSON 记录保留在本地，README 和 [BibTeX](citation.bib) 同步到 Git。公开仓库可以通过上方正式版 PDF 链接获取论文。

[返回 KV Cache 索引](../README.md)
