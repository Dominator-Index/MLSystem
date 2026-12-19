# MLSystem

机器学习系统、LLM推理与工程实践的阅读资料和代码入口。

## 本仓库资料

- **[Kernel · 推理内核优化](Kernel/README.md)** · KACoBench 与 QiMeng-MegaKernel
- **[KV Cache 分类索引](KV-Cache/README.md)** · [DynamicKV baseline 与归档](KV-Cache/BASELINE_ARCHIVE.md) · [Speculative KV 可行性草案](KV-Cache/Speculative-KV/README.md)
- **[Transformers：Special Tokens与Chat Template](transformers/special_tokens/special_tokens.zh-CN.md)** · [English](transformers/special_tokens/special_tokens.en.md)
- **[KV Cache：AMS区域化缓存压缩](KV-Cache/NeurIPS2026-AMS/README.md)** · [PDF](KV-Cache/NeurIPS2026-AMS/paper.pdf)
- **[KV Cache：HeMeR具身智能体结构化缓存复用](KV-Cache/NeurIPS2026-Oral-HeMeR/README.md)** · NeurIPS 2026 Oral · [PDF](KV-Cache/NeurIPS2026-Oral-HeMeR/paper.pdf)
- **[KV Cache：DynamicKV预测式可逆精度分配](KV-Cache/ICLR2027-UnderReview-DynamicKV/README.md)** · ICLR 2027 在审 · [PDF](KV-Cache/ICLR2027-UnderReview-DynamicKV/paper.pdf)
- **[KV Cache：SpeCache投机预取](KV-Cache/ICML2025-SpeCache/README.md)** · ICML 2025 Poster · [正式版 PDF](https://raw.githubusercontent.com/mlresearch/v267/main/assets/jie25a/jie25a.pdf)

- **[KV Cache Tutorial：交互实验与分类阅读](KV-Cache/Tutorial/README.md)** · [在线教程](https://dominator-index.github.io/tutorials/kv-cache/) · [22 篇论文与 11 篇网页资料](KV-Cache/Tutorial/READING_LIST.md)

## 相关代码库与学习资源

| 资源 | 方向 | 本机checkout |
|---|---|---|
| [Awesome-ML-SYS-Tutorial](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial) | ML Systems教程 | `/usr/data/Awesome-ML-SYS-Tutorial` |
| [awesome-production-machine-learning](https://github.com/EthicalML/awesome-production-machine-learning) | 生产机器学习 | `/usr/data/awesome-production-machine-learning` |
| [mojo-gpu-puzzles](https://github.com/modular/mojo-gpu-puzzles) | GPU编程与Mojo | `/usr/data/mojo-gpu-puzzles` |
| [agentic-api](https://github.com/vllm-project/agentic-api) | Agentic API与推理服务 | `/usr/data/agentic-api` |
| [Awesome-LLM-Inference](https://github.com/xlite-dev/Awesome-LLM-Inference) | LLM推理资料 | `/usr/data/Awesome-LLM-Inference` |
| [AdaptiveMassSegment](https://github.com/EIT-NLP/AdaptiveMassSegment) | KV Cache压缩 | `/usr/data/AdaptiveMassSegment` |

## 本地布局

仓库实际位于`/usr/data/MLSystem`，工作区`awesome-exploration-rl/MLSystem`软链接指向整个仓库。

第三方代码库均保留在`/usr/data`，通过本机软链接访问，不嵌套提交到本仓库。公开入口使用上表的GitHub链接；本机路径映射见`local-links.json`（本地文件）。

2026-10-15迁移保留了已有中英文special tokens笔记及AMS原始PDF。原`ML-Systems/MLSystem`仅是指向本仓库的冗余入口，已在合并时去除，避免仓库内部指向自身。迁移与文件校验记录见`migration-20261015.json`（本地文件）。
