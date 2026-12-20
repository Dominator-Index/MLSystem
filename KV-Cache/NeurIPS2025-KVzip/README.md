# KVzip · NeurIPS 2025 Oral

**KVzip: Query-Agnostic KV Cache Compression with Context Reconstruction**

- 作者：Jang-Hyun Kim、Jinuk Kim、Sangwoo Kwon、Jae W. Lee、Sangdoo Yun、Hyun Oh Song。
- 单位：Seoul National University、Neural Processing Research Center、NAVER AI Lab。
- 会议：NeurIPS 2025；官方代码 README 标注 Oral Presentation。
- [正式论文页面](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f4eaa4b8f2d08edb3f0af990d56134ea-Abstract-Conference.html) · [正式 PDF](https://proceedings.neurips.cc/paper_files/paper/2025/file/f4eaa4b8f2d08edb3f0af990d56134ea-Paper-Conference.pdf) · [arXiv](https://arxiv.org/abs/2505.23416)
- [本地 PDF，29 页](paper.pdf) · [中文解读](analysis.md)
- [官方代码](https://github.com/snu-mllab/KVzip) · [本地代码入口](KVzip) · [作者博客](https://janghyun1230.github.io/kvzip/)

## 01 研究问题

一段上下文可能被多个不同问题复用。若按第一个问题的注意力压缩缓存，就可能删掉后续问题需要的内容。

KVzip 不用具体问题给缓存打分，而是让原模型执行“复述上下文”的 teacher-forcing 前向，统计原缓存条目在复述过程中收到的最大注意力，再删除低分 KV。压缩完成后，直接用剩余缓存回答问题，不在每次回答前重新生成整段上下文。

![KVzip 官方方法图](figures/method.png)

## 02 代码归档

- `/usr/data/KVzip`；本目录 `KVzip` 为软链接。
- commit：`5d8472975d286e3da6b52178af39d18904330c0d`。
- 许可证：官方仓库 MIT。

| 入口 | 内容 |
|---|---|
| `model/wrapper.py` | `ModelKVzip`、prefill 与生成接口 |
| `attention/` | Attention 接入、缓存和重要性计算 |
| `demo.py`、`test.py` | 最小示例、显存与时间检查 |
| `eval.py`、`results/parse.py` | 质量评测与汇总 |
| `utils/head_score/` | 预计算的静态 head 分数 |

官方示例 `model.prefill(context, load_score=False)` 做上下文相关评分；`kv.prune(ratio=0.3)` 表示保留约 30% KV。`load_score=True` 使用预计算 head 分数，是另一种开销/质量折中。

官方 README 列出 LLaMA3、Qwen2.5/3、Gemma3 支持；同时说明 Gemma3 当前缺少优化后的实际驱逐 kernel，不能将其质量评测等同于已实现真实显存/延迟收益。此次仅下载与阅读，未安装环境、编译 kernel 或复现实验。

## 03 阅读重点

- Query-agnostic 指不依赖后续任务问题，不代表 attention 不使用 Query 向量。
- Context reconstruction 是用于评分的文本复述，不是 EchoKV 式的 KV 数值预测。
- Chunking 将额外分数矩阵计算限制在块内，但整个评分流程仍包含模型前向，不能声称总成本变为线性。
- 约 2× 是论文指定设置下的 attention 解码延迟收益，不是所有请求端到端速度翻倍。

相关：[EchoKV](../NeurIPS2026-EchoKV/README.md) · [AttentionPredictor](../NeurIPS2025-AttentionPredictor/README.md) · [AsymKV](../NeurIPS2025-AsymKV/README.md)。

官方仓库另链接后续 [Fast KVzip](https://github.com/Janghyun1230/FastKVzip)，本目录只归档原 KVzip，不混用后续方法的结果。

归档日期：2026-12-20。方法图来自官方仓库 `images/method.png`。

PDF SHA-256：`d0488b72e41b370d8298dc34e6aecff3197de53340a9264c9d2ff4dbdfdcded5`。

[返回 KV Cache 索引](../README.md)
