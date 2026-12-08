# PM-KVQ · ICLR 2026

**PM-KVQ: Progressive Mixed-precision KV Cache Quantization for Long-CoT LLMs**

- 作者：Tengxuan Liu, Shiyao Li, Jiayi Yang, Tianchen Zhao, Feng Zhou, Xiaohui Song, Guohao Dai, Shengen Yan, Huazhong Yang, Yu Wang。
- 会议：ICLR 2026。归档 PDF 首页标注为已发表的会议论文。
- [正式论文页面](https://proceedings.iclr.cc/paper_files/paper/2026/hash/afb8caec018d3c8f6ef8b81fa52386fe-Abstract-Conference.html) · [原生 PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/afb8caec018d3c8f6ef8b81fa52386fe-Paper-Conference.pdf)
- [arXiv](https://arxiv.org/abs/2505.18610) · [作者代码](https://github.com/thu-nics/PM-KVQ)
- 本地 PDF：当前目录的 `paper.pdf`。PDF 保留在本地，公开仓库可通过上面的原文链接获取。

## 01 方法要点

PM-KVQ 面向长思维链生成，随生成过程逐步降低 KV 精度，并利用 Transformer block 的敏感性分配混合精度预算。论文还使用位置插值处理长上下文校准问题。[来源：ICLR 论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/afb8caec018d3c8f6ef8b81fa52386fe-Abstract-Conference.html)

这里需要区分 Transformer block（模型层）与 KV storage block（缓存存储块）。两种“block”对应不同的分配粒度。

## 02 在 DynamicKV 中的角色

它是 [DynamicKV](../ICLR2027-UnderReview-DynamicKV/README.md) §5.1 的直接实验 baseline。DynamicKV Figure 4 标记为 **4/4**，报告 GPU KV 占用为 BF16 参考的 **26.6%**。这个实验标记需要结合 PM-KVQ 的混合精度策略理解。

DynamicKV 在相关工作中将 PM-KVQ 归为逐步降精度的方法，进而研究历史区域重新重要时的可逆恢复。

## 03 带着问题读

1. 精度调整由生成进度、内存压力和层敏感性如何共同决定？
2. 长上下文校准怎样影响精度配置？
3. 单向降低精度遇到历史资料再次被访问时，可能产生什么影响？

## 04 归档

2026-12-08 从 [Tutorial 的 PM-KVQ 归档](../Tutorial/Papers/03-Quantization/P10-ICLR2026-PM-KVQ/README.md) 复用原生 PDF，已核对标题、PDF 格式和 SHA-256。

[返回 baseline 索引](../README.md#02-dynamickv-的直接实验-baseline) · [归档校验](../BASELINE_ARCHIVE.md)
