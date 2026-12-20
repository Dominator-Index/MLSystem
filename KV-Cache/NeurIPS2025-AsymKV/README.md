# AsymKV · NeurIPS 2025

**Homogeneous Keys, Heterogeneous Values: Exploiting Local KV Cache Asymmetry for Long-Context LLMs**

- 作者：Wanyun Cui、Mingwei Xu；Shanghai University of Finance and Economics。
- 会议：NeurIPS 2025，Poster。
- [正式论文页面](https://proceedings.neurips.cc/paper_files/paper/2025/hash/750b0f9fccafad88e0da366315e03d1a-Abstract-Conference.html) · [会议展示页面](https://neurips.cc/virtual/2025/poster/117046) · [OpenReview](https://openreview.net/forum?id=cvFFar8cAr) · [arXiv](https://arxiv.org/abs/2506.05410)
- [论文 PDF，23 页](paper.pdf) · [官方海报 PNG（低分辨率）](poster.png) · [中文解读](analysis.md)
- [官方代码](https://github.com/the-scale-lab/Asymkv) · [本地代码入口](AsymKV)

## 01 研究问题

邻近 token 的注意力权重往往相近，但 Value 携带的内容可能很不一样。因此，不能因为 Key 容易合并，就对 Value 使用同样的平均或加权规则。

AsymKV 用梯度平方构造的对角曲率近似合并 Key；Value 求和，并记录每份合并缓存代表的 token 数量，在注意力分母中校正。**Value 合并的无损性以 Key 已被替换为相同表示为前提，不代表整个压缩过程无损。**

![AsymKV 方法图，来自官方代码仓库](figures/method.png)

## 02 代码归档

代码克隆于 `/usr/data/AsymKV`，本目录 `AsymKV` 为软链接。

```text
771ce4db0292f7e8c9519edf37f7e161beb2c103
```

| 入口 | 内容 |
|---|---|
| `Asymkv_model_generate.py` | 分块处理、计算 Key 梯度与生成示例 |
| `asymkv/method/asymkv.py` | 缓存合并、曲率加权、基数维护 |
| `asymkv/method/asymkv_forward/` | Llama、Mistral、Qwen2 等 attention 接入 |
| `pred.py`、`eval.py` | LongBench 推理与评测 |
| `visual/` | KV 分布分析与可视化 |

官方 README 的 `compress_forward.py` 和 `visual_asymkv.ipynb` 在当前 commit 中未找到，应按实际文件检查入口。README 将支持 AsymKV 的 Triton/FlashAttention kernel 列为 TODO。

此次仅归档和静态阅读，未安装依赖或复现实验。公开代码存在基数截断等与理想等价式不同的处理，详见解读第 9 节；不应直接将理论无损性套用到全部代码路径。

## 03 相关阅读

- [AttentionPredictor](../NeurIPS2025-AttentionPredictor/README.md)：沿生成时间预测未来注意力，用于 KV 选择与预取。
- [TAPPA](../ICLR2026-TAPPA/README.md)：解释 Query 时间变化与注意力模式，指导层级预算。
- AsymKV 研究的是**历史缓存位置之间的局部结构与合并表示**，不是训练时间序列预测器。

## 04 原始文件

PDF 下载自 [NeurIPS proceedings](https://papers.neurips.cc/paper_files/paper/2025/file/750b0f9fccafad88e0da366315e03d1a-Paper-Conference.pdf)。海报来自会议页面 Poster 按钮链接的 [NeurIPS 原始 PNG](https://neurips.cc/media/PosterPDFs/NeurIPS%202025/117046.png?t=1763997259.7767694)，当前返回文件仅 170 × 256 像素，保留原件，未伪造高清版本。对应 PDF 地址返回 404。SlidesLive 图片仅为标题封面，未当作海报归档；方法图来自官方仓库 `assets/method.png`。

归档日期：2026-12-20。

[返回 KV Cache 索引](../README.md)
