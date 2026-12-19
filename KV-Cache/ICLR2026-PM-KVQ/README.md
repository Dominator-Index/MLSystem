# PM-KVQ · ICLR 2026

**PM-KVQ: Progressive Mixed-precision KV Cache Quantization for Long-CoT LLMs**

- 作者：Tengxuan Liu, Shiyao Li, Jiayi Yang, Tianchen Zhao, Feng Zhou, Xiaohui Song, Guohao Dai, Shengen Yan, Huazhong Yang, Yu Wang。
- 会议：ICLR 2026。归档 PDF 首页标注为已发表的会议论文。
- [正式论文页面](https://proceedings.iclr.cc/paper_files/paper/2026/hash/afb8caec018d3c8f6ef8b81fa52386fe-Abstract-Conference.html) · [原生 PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/afb8caec018d3c8f6ef8b81fa52386fe-Paper-Conference.pdf)
- [arXiv](https://arxiv.org/abs/2505.18610) · [作者代码](https://github.com/thu-nics/PM-KVQ)
- 本地 PDF：当前目录的 `paper.pdf`。PDF 已随阅读笔记归档到 Git，亦可通过上面的原文链接获取。

## 01 方法要点

PM-KVQ 面向长思维链生成，随生成过程逐步降低 KV 精度，并利用 Transformer block 的敏感性分配混合精度预算。论文还使用位置插值处理长上下文校准问题。[来源：ICLR 论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/afb8caec018d3c8f6ef8b81fa52386fe-Abstract-Conference.html)

这里需要区分 Transformer block（模型层）与 KV storage block（缓存存储块）。两种“block”对应不同的分配粒度。

## 02 在 DynamicKV 中的角色

它是 [DynamicKV](../ICLR2027-DynamicKV/README.md) §5.1 的直接实验 baseline。DynamicKV Figure 4 标记为 **4/4**，报告 GPU KV 占用为 BF16 参考的 **26.6%**。这个实验标记需要结合 PM-KVQ 的混合精度策略理解。

DynamicKV 在相关工作中将 PM-KVQ 归为逐步降精度的方法，进而研究历史区域重新重要时的可逆恢复。

## 03 带着问题读

1. 精度调整由生成进度、内存压力和层敏感性如何共同决定？
2. 长上下文校准怎样影响精度配置？
3. 单向降低精度遇到历史资料再次被访问时，可能产生什么影响？

## 04 归档

2026-12-08 从 [Tutorial 的 PM-KVQ 归档](../Tutorial/Papers/03-Quantization/P10-ICLR2026-PM-KVQ/README.md) 复用原生 PDF，已核对标题、PDF 格式和 SHA-256。

[返回 baseline 索引](../README.md#02-dynamickv-的直接实验-baseline) · [归档校验](../BASELINE_ARCHIVE.md)

## 05 作为可训练缓存策略的代码基础

官方仓库已克隆到 `/usr/data/PM-KVQ`，本目录通过 [PM-KVQ](PM-KVQ) 软链接访问。检查版本：`c8a2bff80628a3c476c057aa42e13d5e5c55196f`。已配置运行环境并完成基础缓存测试，尚未实现预测器。数据、模型与验证范围见 [01 · 资源和环境](01-Resources-and-Environments.md)。

可以复用量化器、校准流程和评测脚本。主要接入位置：

| 部分 | 官方源码位置（相对代码仓库） | 后续用途 |
|---|---|---|
| 量化与打包 | `pm_kvq/quantization/quantizer/` | 复用量化、反量化与低比特打包 |
| 真量化缓存 | `pm_kvq/quantization/methods/pm_kvq/progressive/progressive_quantized_cache.py` | 改成支持按 token 块管理精度的缓存 |
| 模型接入 | `pm_kvq/quantization/methods/pm_kvq/apply_pmkvq.py` | 接入新缓存与策略 |
| 注意力实现 | `pm_kvq/quantization/methods/pm_kvq/progressive/progressive_modeling_{llama,qwen2}.py` | 假量化路径；研究如何采集预测器观测 |
| 评测入口 | `scripts/evaluation.py` | 沿用基线评测流程 |

原实现的历史主体缓存使用每层一个 `n_kv_bits[layer_idx]`，超过层预算后整体降精度；sink 和近期窗口另行处理。它尚不支持每 128 个 token 一块、每块独立选择精度。代码中的量化 `group_size=128` 也不能直接等同于这个 token 分块。

拟增加独立的块级预测器与预算分配策略：对 32K 上下文建立 256 个 token 块，共享预测器参数、分别保存时间状态。GRU 和 SSM 使用相同输入、预测目标和预算规则进行比较。预测器训练时冻结语言模型。

必须明确两项实现边界：

- 原缓存单向降精度，不提供历史高精度恢复。若策略需要重新升精度，须额外保留高精度副本或残差，并计入存储、传输成本；单纯把低比特数值转成高比特不能恢复丢失的信息。
- 官方具有 fake 和 real 两条路径。假量化可以验证量化对质量的影响，但不能据此报告真实显存节省或速度收益；真量化路径也需要实际测量反量化临时空间、统计采集和预测开销。
