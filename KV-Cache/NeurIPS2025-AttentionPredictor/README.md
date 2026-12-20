# AttentionPredictor · NeurIPS 2025

**AttentionPredictor: Temporal Patterns Matter for KV Cache Compression**

- 作者：Qingyue Yang、Jie Wang、Xing Li、Zhihai Wang、Chen Chen、Lei Chen、Xianzhi Yu、Wulong Liu、Jianye Hao、Mingxuan Yuan、Bin Li。
- 会议：NeurIPS 2025，Poster，主会论文。
- [官方展示页面](https://neurips.cc/virtual/2025/loc/san-diego/poster/118927) · [正式论文页面](https://proceedings.neurips.cc/paper_files/paper/2025/hash/c9ffae6711fb9c28121795c80ec77b70-Abstract-Conference.html) · [OpenReview](https://openreview.net/forum?id=Guar1tumDr)
- [论文 PDF：33 页，含附录](paper.pdf) · [官方 Poster：原始 PNG](poster.png) · [中文解读](analysis.md)
- [作者代码](https://github.com/MIRALab-USTC/LLM-AttentionPredictor) · [本地代码入口](LLM-AttentionPredictor)

## 01 方法定位

把最近若干步的注意力排列成“解码时间 × 历史位置”的二维序列，用独立训练的轻量 CNN 预测下一步注意力，再选择需要保留或从 CPU 预取的 KV 块。LLM 本身不需要为预测器重新训练，同一 LLM 的各层与头复用同一组预测器参数。

这与“可训练、即插即用的 KV 时间序列预测外挂”构想直接相关，是必须比较的已有方法。它使用 CNN，不是 GRU/SSM；后续研究不能仅凭换一种预测网络就声称首次引入可学习时间建模。

## 02 Poster

![AttentionPredictor 官方 Poster](poster.png)

下载源：[NeurIPS 官方 PNG](https://neurips.cc/media/PosterPDFs/NeurIPS%202025/118927.png)。页面链接提供的是 PNG；同名 `.pdf` 地址返回 404。本目录保留官方原始图片，没有将图片另存为 PDF 后冒充原版海报。

**版本差异：** poster 将预测器标为 “27MB”，正式论文介绍为约 21KB，Table 13 为约 4.9K 参数，本地公开权重文件约 22KB；poster 未说明 27MB 的统计口径，不宜混用。官方代码 README 的 “16×” 也与正式论文的 “13×” 不同，本笔记以正式会议论文及具体实验配置为准。

## 03 代码与权重

- 克隆到 `/usr/data/LLM-AttentionPredictor`，本目录通过同名软链接访问。
- commit：`8196868c4297e6ff5d3d5c0ec922aa017c38e7b5`。
- 核心：`src/llama_attention/attnpred_llama_attention.py`，包括 CNN 和 Llama attention 替换模块。
- 权重：`model/CNN_llama3.1_alltask_5case/best_model.pth`、`model/CNN_longchat_alltask_5case/best_model.pth`。
- 评测入口：`src/evaluation/LongBench/`、`src/evaluation/gsm8k/`。

仓库提供 LongChat 和 Llama3.1 的接入，不代表已经支持本机的 Qwen3。当前只下载并检查源码，没有安装其专用环境或运行 benchmark；也未确认这个 checkout 完整覆盖论文的异步 CPU 预取系统和训练流程。

## 04 关联阅读

- [TAPPA · ICLR 2026](../ICLR2026-TAPPA/README.md)：同团队后续分析，解释注意力的可预测性，并据此分配缓存预算。
- [DynamicKV](../ICLR2027-DynamicKV/README.md)：预测区域未来需求与低精度风险，并动态恢复精度。
- [我们复现的局部注意力轨迹](../ICLR2027-DynamicKV/experiments/figure1/README.md)：用于观察历史区域关注度变化，不等于验证预测器效果。

## 05 来源校验

归档：2026-12-20。论文来自官方 proceedings：

https://proceedings.neurips.cc/paper_files/paper/2025/file/c9ffae6711fb9c28121795c80ec77b70-Paper-Conference.pdf

```text
paper.pdf  SHA-256 124c39f25cd51ea266cc3a4d44eecfa547c27e4fc33f07842187a79277f900f9
poster.png SHA-256 74ce3b688362ecbe2e2ce4cdb2c0fb1350cf0ed23783e14b3d51bbfeaefb32d4
```

[返回 KV Cache 索引](../README.md)
