# TAPPA · ICLR 2026

**Why Attention Patterns Exist: A Unifying Temporal Perspective Analysis**

- 作者：Qingyue Yang、Jie Wang、Xing Li、Yinqi Bai、Xialiang Tong、Huiling Zhen、Jianye Hao、Mingxuan Yuan、Bin Li。作者顺序与拼写以 PDF 为准。
- 会议：ICLR 2026，已发表会议论文。
- [正式论文页面](https://proceedings.iclr.cc/paper_files/paper/2026/hash/5f3ebdc66dd46b217cbcc7e21c6ef156-Abstract-Conference.html) · [官方展示页面](https://iclr.cc/virtual/2026/poster/10008946) · [OpenReview](https://openreview.net/forum?id=XhqoDBouWS)
- [论文 PDF：29 页，含附录](paper.pdf) · [官方 Poster PNG](poster.png) · [中文解读](analysis.md)
- [官方代码](https://github.com/MIRALab-USTC/LLM-TAPPA) · [本地代码入口](LLM-TAPPA)

## 01 研究问题

TAPPA 从时间维度解释注意力为什么呈现重复访问、斜线、周期等模式：历史 Key 固定时，Query 的变化，以及 Q/K 与 RoPE 的共同作用，决定注意力随时间怎样变化。

它进一步把 Query 自相似度作为一个代理信号：变化更大的层获得更多 KV 预算；在结构剪枝中，将该信号与 ShortGPT 的 Block Influence 联合使用。它不是另一个用于直接预测下一步分数的 CNN。

![TAPPA 概览，来自官方代码仓库](figures/overview.png)

## 02 代码归档

- `/usr/data/LLM-TAPPA`，本目录 `LLM-TAPPA` 为软链接。
- commit：`78effb7c52c6d31ea03b6c6ec982c0ec0eebabb8`。
- `KVCache/`：KV 预算分配与 LongBench 评测；包含 Llama、Qwen2 attention 接入。
- `Prune/`：计算 BI、q-similarity，生成剪枝顺序并评测。
- 官方 README 将 `Visualization/` 标为待发布；不能声称所有论文画图脚本已齐。

仅完成下载、源码入口与文档核对，尚未安装运行环境或复现实验。仓库内必要的模型/任务 JSON 配置保留原样，阅读目录不新增 JSON/BibTeX。

## 03 两篇文章怎样一起读

先读 [AttentionPredictor · NeurIPS 2025](../NeurIPS2025-AttentionPredictor/README.md)：怎样训练一个注意力时间序列预测器。再读 TAPPA：哪些模式容易预测，以及不能统一对待所有层的原因。它们是同团队相关工作，但研究目标和下游动作不同。

对我们正在考虑的时序缓存策略，TAPPA 提醒：应检查不同层、不同 head 的预测难度，不能只用一个平均误差判断整体可用性。更多边界见[解读](analysis.md)。

## 04 Poster 与来源校验

![TAPPA 官方 Poster](poster.png)

官方 poster 下载源：[ICLR PNG](https://iclr.cc/media/PosterPDFs/ICLR%202026/10008946.png)。论文来自用户指定的[正式 PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/5f3ebdc66dd46b217cbcc7e21c6ef156-Paper-Conference.pdf)。原始文件均未修改。

归档日期：2026-12-20。

```text
paper.pdf  SHA-256 85fa5631ca6b81c76f2910b631b1925f1b31c81d9559feab1cb6987a2b4078c3
poster.png SHA-256 82e13d762ce8e63ad150e5cd4434a66b329cd892686a6e138f0545c543d34f5d
```

[返回 KV Cache 索引](../README.md)
