# KIVI · ICML 2024

**KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache**

- 作者：Zirui Liu, Jiayi Yuan, Hongye Jin, Shaochen Zhong, Zhaozhuo Xu, Vladimir Braverman, Beidi Chen, Xia Hu。
- 会议：ICML 2024，PMLR 235，32332–32344。
- [正式论文页面](https://proceedings.mlr.press/v235/liu24bz.html) · [原生 PDF](https://raw.githubusercontent.com/mlresearch/v235/main/assets/liu24bz/liu24bz.pdf) · [作者代码](https://github.com/jy-yuan/KIVI)
- 本地 PDF：当前目录的 `paper.pdf`。PDF 已随阅读笔记归档到 Git，亦可通过上面的原文链接获取。

## 01 方法要点

KIVI 利用 K 与 V 的分布差异，分别采用按通道和按 token 的量化方式。阅读时先理解量化分组、缩放参数和高精度残留窗口，再看低比特压缩如何影响实际访存与生成质量。[来源：ICML 论文](https://proceedings.mlr.press/v235/liu24bz.html)

## 02 在 DynamicKV 中的角色

它是 [DynamicKV](../ICLR2027-DynamicKV/README.md) §5.1 的直接实验 baseline。DynamicKV 使用 **4/4** 配置，报告 GPU KV 占用为 BF16 参考的 **26.6%**。标题中的 2bit 是 KIVI 原论文的研究重点，不能代替后续论文的具体实验设置。

这组对照帮助判断动态精度分配相对固定低比特配置的收益。26.6% 仅对应 DynamicKV 的 KV 存储统计口径。

## 03 带着问题读

1. 为什么 key 按通道量化，而 value 按 token 量化？
2. 分组大小、量化元数据和高精度残留部分分别占多少内存？
3. 如果用低精度 K 计算注意力来决定恢复精度，哪些量化误差可能导致漏触发？

## 04 归档

2026-12-08 从 [Tutorial 的 KIVI 归档](../Tutorial/Papers/03-Quantization/P06-ICML2024-KIVI/README.md) 复用原生 PDF，已核对标题、PDF 格式和 SHA-256。

[返回 baseline 索引](../README.md#02-dynamickv-的直接实验-baseline) · [归档校验](../BASELINE_ARCHIVE.md)

## 05 最小复现实验

[Figure 2：Llama-2-13B 的 K/V 数值分布](experiments/figure2/README.md)。已完成第 16、31 层 head 0 的单样本前向，保存 3D 图、热力图、原始缓存和可重跑脚本。
