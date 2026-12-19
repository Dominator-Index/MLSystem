# DynamicKV

**DynamicKV: Predictive and Reversible KV-Cache Precision Allocation for Agentic LLM Inference**

- 会议：**ICLR 2027，已录用**（录用状态由仓库维护者于 2026-12-19 确认；当前归档 PDF 仍为匿名评审版本）。
- 作者：匿名，双盲评审版本。
- 本地论文：[paper.pdf](paper.pdf)，18 页，包含附录。
- 方向：LLM Agent 推理、KV Cache 量化、动态混合精度、CPU/GPU 内存管理。

## 内容概览

智能体工作流和长链推理会反复访问历史上下文。某段 KV 状态暂时受到较少关注，并不意味着它之后不再重要，因此单向降低精度或删除缓存可能影响后续推理。

DynamicKV 将历史 KV 状态划分为与存储块对齐的区域，周期性预测下一阶段的注意力需求和降低精度的风险，并利用两者的乘积安排固定比例的 GPU KV 字节预算下的精度分配。每个区域在 GPU 上保留低比特基础表示，在主机内存中保留可恢复残差。当区域再次重要时，通过残差恢复近似的高比特表示，实现反复降精度与恢复。论文评估了智能体工作流、数学推理及推理吞吐表现。这是一份归档概览，具体预算定义、传输开销和实验设置见原文。

## 相关阅读与研究草案

- [直接实验 baseline 与其他引用](../README.md#02-dynamickv-的直接实验-baseline)：KIVI、MiKV、PM-KVQ 的独立目录、原文来源和实验配置。
- [三篇 baseline 归档校验](../BASELINE_ARCHIVE.md)：本地 PDF、大小、页数和 SHA-256。
- [Speculative KV 可行性草案](../Speculative-KV/README.md)：当前 Query 触发恢复、低精度 K 漏报、局部补算、跨层依赖与实验计划。

## 本地实验

- [Figure 1 · AIME24 注意力轨迹](experiments/figure1/README.md)：Qwen3-8B、128-token 区域、最多 32K 输出的观测实验。

## 来源与校验

- [OpenReview 论文页面](https://openreview.net/forum?id=ReOTai8HD3)
- [OpenReview PDF](https://openreview.net/pdf?id=ReOTai8HD3)
- [公开镜像的论文元数据页面](https://potentialpaper.com/s/30350)
- [本次实际下载的原文镜像 PDF](https://pdfs.potentialhedge.com/pdf/34911d04b53640f76e545025c95b9b3cd50ad53755352d40574fab3082c7ecf9.pdf)

归档日期：2026-12-07。OpenReview 直接下载遇到浏览器验证，因此使用与同一 OpenReview 记录关联的公开 PDF 镜像。已核对首页标题、在审标注、PDF 格式和页数，文件 SHA-256 与镜像文件名一致。仓库根目录的 `manifest.jsonl` 和 `download_summary.json` 保存下载记录与校验结果。JSON 元数据按仓库约定仅保留在本地。
