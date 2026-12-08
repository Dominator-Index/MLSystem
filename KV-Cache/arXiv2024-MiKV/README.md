# MiKV · arXiv 2024

**No Token Left Behind: Reliable KV Cache Compression via Importance-Aware Mixed Precision Quantization**

- 作者：June Yong Yang, Byeongwook Kim, Jeongin Bae, Beomseok Kwon, Gunho Park, Eunho Yang, Se Jung Kwon, Dongsoo Lee。
- 版本：arXiv:2402.18096，2024。此目录按已核验的预印本信息命名。
- [论文页面](https://arxiv.org/abs/2402.18096) · [原生 PDF](https://arxiv.org/pdf/2402.18096)
- 本地 PDF：当前目录的 `paper.pdf`。PDF 保留在本地，公开仓库可通过上面的原文链接获取。

## 01 方法要点

MiKV 根据 token 重要性分配精度，重要部分保留较高精度，其余历史仍通过低精度表示保留。它适合用来理解“保留信息”和“分配比特”之间的关系，以及混合精度缓存的管理成本。[来源：原论文](https://arxiv.org/abs/2402.18096)

## 02 在 DynamicKV 中的角色

它是 [DynamicKV](../ICLR2027-UnderReview-DynamicKV/README.md) §5.1 的直接实验 baseline。DynamicKV 标记其配置为 **4/16 混合精度**，报告 GPU KV 占用为 BF16 参考的 **41.3%**。

这里的 4/16 表示混合精度档位。理解具体布局时应查看论文实现，避免将它读成所有 K 为 4 bit、所有 V 为 16 bit。对比 DynamicKV 时还要控制 GPU 预算，因为主表报告的占用不同。

## 03 带着问题读

1. Token 重要性依据哪些观测量，多久更新一次？
2. 当一个历史区域重新重要时，系统实际还保留哪些可用信息？
3. 混合精度分配的收益，有多少来自额外的高精度容量？

## 04 归档

2026-12-08 从 [Tutorial 的 MiKV 归档](../Tutorial/Papers/03-Quantization/P07-arXiv2024-MiKV/README.md) 复用原生 PDF，已核对标题、PDF 格式和 SHA-256。

[返回 baseline 索引](../README.md#02-dynamickv-的直接实验-baseline) · [归档校验](../BASELINE_ARCHIVE.md)
