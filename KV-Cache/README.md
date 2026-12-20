# KV Cache 阅读索引

按研究方向整理。目录名保留会议或预印本年份与方法名，论文状态以各目录的来源说明为准。

## 01 教程与研究笔记

- [System-Aware KV Cache Optimization · ACL 2026 Findings](ACL2026-SystemAwareKVCache/README.md)：按时间、空间、结构三个维度整理 KV 系统优化；[配套资料仓库](https://github.com/jjiantong/Awesome-KV-Cache-Optimization)。

- [KV Cache Tutorial：分类阅读与交互实验](Tutorial/README.md) · [在线中英文教程](https://dominator-index.github.io/tutorials/kv-cache/)
- [Attention share：从 token 权重到区域占比](https://dominator-index.github.io/tutorials/kv-cache/attention-share.html)
- [Speculative KV：低比特常驻、运行时校验与按需恢复的可行性](Speculative-KV/README.md)。研究草案，包含执行流程、公式、相关工作和实验计划。
- [01 · KV Cache 量化中的零空间与 K/V 联合补偿](Null-Space-KV/01-Null-Space-KV-Quantization.md) · 等价表示、离散舍入与未来 Query 验证。
- [研究构想 01 · 共享前缀时，每个请求都少读 KV，整批能少读多少？](BrainStorm/01-Shared-Prefix-KV-Quantization.md)
- [研究构想 02 · SparDA 用一个 Forecast 代替多个 Query，丢掉了什么？](BrainStorm/02-SparDA-Prefetch-Bottleneck.md)

## 02 DynamicKV 的直接实验 baseline

依据 [DynamicKV](ICLR2027-DynamicKV/README.md) PDF 的 §5.1（第 7 页）与 Figure 4（第 8 页）。论文直接比较 **KIVI、MiKV、PM-KVQ**，并使用 Full KV 作为参考条件。

| 方法与阅读笔记 | 会议或版本 | 核心思路 | DynamicKV 中的实验标记 | GPU KV 占用，相对 BF16 |
|---|---|---|---|---|
| [KIVI](ICML2024-KIVI/README.md) | ICML 2024 | K 按通道、V 按 token 量化 | 4/4 | 26.6% |
| [MiKV](arXiv2024-MiKV/README.md) | arXiv 2024 | 根据 token 重要性保留不同精度 | 4/16，混合精度 | 41.3% |
| [PM-KVQ](ICLR2026-PM-KVQ/README.md) | ICLR 2026 | 随生成过程逐步调整混合精度 | 4/4 | 26.6% |
| [DynamicKV](ICLR2027-DynamicKV/README.md) | ICLR 2027，已录用 | 预测需求与降精度风险，可逆加载残差 | 低比特基础表示与残差恢复 | 28.3% |
| Full KV | 参考条件 | 完整 BF16 KV Cache | BF16 | 100% |

这些百分比是 DynamicKV 所报告设置下的 **GPU KV 存储占用**，具体定义见原文。数值会随配置改变，不能直接当作包含模型权重、临时缓冲和 CPU 副本的总内存比例。主表各方法的预算也有差异，复现实验时需要另做同预算比较。

KIVI 的标题包含“2bit”，这里仍按 DynamicKV 实际采用的 4/4 配置记录。MiKV 的 4/16 表示混合精度档位，不能理解为统一的 K=4 bit、V=16 bit。

建议阅读顺序为 **KIVI → MiKV → PM-KVQ → DynamicKV**，依次理解量化粒度、重要性分配、时间变化和可逆恢复。

三篇 baseline 的原生 PDF 均已保存在本地各目录的 `paper.pdf`，复用了 Tutorial 中已校验的归档，原文件保留。PDF、阅读笔记与来源一同同步到 Git。完整记录见 [归档校验报告](BASELINE_ARCHIVE.md) 和 [CSV 清单](dynamickv-baselines.csv)。

## 03 DynamicKV 引用的其他优化方法

下列 11 篇出现在 DynamicKV 的相关工作中，已收录在 Tutorial。这里提供分类入口，区分它们与上面的直接实验 baseline。

| 类别 | 方法 | 阅读关注点 |
|---|---|---|
| 量化 | [KVQuant · NeurIPS 2024](Tutorial/Papers/03-Quantization/P08-NeurIPS2024-KVQuant/README.md) | 表示方式、离群值与量化误差 |
| 量化 | [ChanMix · ICLR 2026](Tutorial/Papers/03-Quantization/P09-ICLR2026-ChanMix/README.md) | 通道敏感性与精度分配 |
| 量化与缓存迁移 | [QEvict · arXiv 2026](Tutorial/Papers/03-Quantization/P12-arXiv2026-QEvict/README.md) | 根据累计注意力在多个缓存层级间迁移 |
| Token 保留 | [H2O · NeurIPS 2023](Tutorial/Papers/04-Eviction/P13-NeurIPS2023-H2O/README.md) | 历史重要性与近期性 |
| Token 保留 | [StreamingLLM · ICLR 2024](Tutorial/Papers/04-Eviction/P14-ICLR2024-StreamingLLM/README.md) | Attention sink 与滑动窗口 |
| Token 保留 | [FastGen · ICLR 2024](Tutorial/Papers/04-Eviction/P15-ICLR2024-FastGen/README.md) | 不同注意力头的缓存策略 |
| Token 保留 | [SnapKV · NeurIPS 2024](Tutorial/Papers/04-Eviction/P16-NeurIPS2024-SnapKV/README.md) | Prompt 观察窗口与重要 token 选择 |
| 跨层预算 | [PyramidKV · arXiv 2024](Tutorial/Papers/04-Eviction/P17-arXiv2024-PyramidKV/README.md) | 按层分配保留预算 |
| 时间变化 | [TRIM-KV · ICLR 2026](Tutorial/Papers/04-Eviction/P18-ICLR2026-TRIM-KV/README.md) | 保留分数随时间衰减 |
| 推理过程 | [ThinKV · ICLR 2026](Tutorial/Papers/04-Eviction/P19-ICLR2026-ThinKV/README.md) | Thought 重要性、量化与淘汰 |
| 未来需求 | [LookaheadKV · ICLR 2026](Tutorial/Papers/04-Eviction/P20-ICLR2026-LookaheadKV/README.md) | Prefill 阶段的需求预测 |

每篇的完整标题、原文链接和本地 PDF 位置见对应笔记。基础架构与系统论文另见 [完整阅读清单](Tutorial/READING_LIST.md)。

## 04 区域压缩与结构化复用

- [EchoKV · NeurIPS 2026](NeurIPS2026-EchoKV/README.md)：保留 anchor 层与部分通道，训练线性网络重建其余 KV；支持从 FullKV 按需转换。

- [AsymKV · NeurIPS 2025](NeurIPS2025-AsymKV/README.md)：局部 Key 合并、Value 求和与基数归一化；包含论文、官方海报、代码入口和中文解读。

- [AMS · NeurIPS 2026](NeurIPS2026-AMS/README.md)
- [HeMeR · NeurIPS 2026 Oral](NeurIPS2026-Oral-HeMeR/README.md)

- [KVSlimmer · arXiv 2026](arXiv2026-KVSlimmer/README.md)：基于 AsymKV 的免反向传播相邻 KV 合并；[公式与理论边界](arXiv2026-KVSlimmer/analysis.md)。

## 05 卸载与投机预取

- [SpeCache · ICML 2025 Poster](ICML2025-SpeCache/README.md)：GPU 低精度副本、CPU 原始 KV 与下一步高精度预取。与 Speculative KV 草案直接相关。

## 06 稀疏注意力与 KV 异步选择

| 论文 | 选择依据 | 主要优化 |
|---|---|---|
| [InfLLM · NeurIPS 2024](NeurIPS2024-InfLLM/README.md) | 用代表 Key 检索窗口外的历史块 | 免训练长上下文外推与 CPU/GPU 分层缓存 |
| [InfLLM-V2 · ICLR 2026](ICLR2026-InfLLM-V2/README.md) | 当前层按 Query 选块 | 稠密与块稀疏切换，减少长序列 KV 读取 |
| [SparDA · NeurIPS 2026](NeurIPS2026-SparDA/README.md) | 下一层需要的 KV 块 | 从 CPU 预取到 GPU |
| [AsyncSpade · ICML 2026](ICML2026-AsyncSpade/README.md) | 下一解码步的 Query | 按 token 筛选历史 KV |

更新日期 2026-12-17。


## 07 注意力时间建模与可预测性

- [AttentionPredictor · NeurIPS 2025](NeurIPS2025-AttentionPredictor/README.md)：学习注意力二维时间序列，预测下一步 KV 选择并跨 token 预取；含正式 PDF、官方 poster、代码与预训练预测器入口。
- [TAPPA · ICLR 2026](ICLR2026-TAPPA/README.md)：分析 Query 连续性与 RoPE 对注意力模式的作用，以 q-similarity 指导层级缓存预算和结构剪枝；含正式 PDF、官方 poster 与代码。

两者分别回答“怎样预测”和“哪些模式容易预测”，应作为可训练 KV 时序外挂的直接相关工作阅读。

## 08 多问题复用与任务无关驱逐

- [KVzip · NeurIPS 2025 Oral](NeurIPS2025-KVzip/README.md)：通过上下文复述给 KV 打分，压缩一次后支持不同问题复用；含正式 PDF、方法图、中文解读及代码入口。
