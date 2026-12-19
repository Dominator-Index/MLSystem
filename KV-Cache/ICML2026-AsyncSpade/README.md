# AsyncSpade · Efficient Test-Time Scaling with Asynchronous Sparse Decoding

Shuqing Luo 等 · ICML 2026 · PMLR 306，82315–82329

[正式版 PDF](ICML2026.pdf) · [PMLR](https://proceedings.mlr.press/v306/luo26g.html) · [本地 arXiv v1](paper.pdf) · [arXiv](https://arxiv.org/abs/2510.07486) · [代码](https://github.com/UNITES-Lab/AsyncSpade) · [索引](../README.md)

[本地官方仓库](AsyncSpade/) · 截至 2026-12-17，官方 main 分支只有初始提交 d320f4a，包含 README、许可证和 .gitignore，尚未提供算法源码。

## 01 为什么筛选 KV 反而拖慢解码？

长推理链会累积大量 KV。若每步等真实 Query 生成后再扫描历史 Key、选出重要 token，后续注意力计算就必须等待筛选完成。按页筛选可以降低选择开销，但一个重要 token 可能使整页都被读入。

## 02 用历史 Query 提前一步选 token

在第 $t$ 步，系统保存近期 Query。它用岭回归估计历史 Query 的组合权重，把学到的时间关系向前移动一步，预测 $\widehat q_{t+1}$。多个窗口的预测经过平均汇合，无需重新训练模型。

预测 Query 用来对历史 Key 打分，提前准备下一次解码的 token 索引。缓存筛选和模型前向由不同执行资源承担，尽量并行完成。到下一步，真实 Query 在选出的 KV 上执行注意力。预测偏差主要通过漏掉重要 token 影响结果。

## 03 系统收益如何衡量？

用户提供的 arXiv v1 在 Qwen3-8B 和 Qwen3-32B 的实验中报告，相对 Quest，每输出 token 耗时（TPOT）降低超过 20%，相对全注意力降低至少 50%。这些数字对应原文实验配置。复现需同时比较 GPU 总数、并发、上下文长度、选择预算和推理准确率，尤其要计入承担筛选工作的 GPU。

## 04 与零空间量化的连接

[零空间量化笔记](../Null-Space-KV/01-Null-Space-KV-Quantization.md)中的难点是写入 KV 时无法知道未来 Query。可以把 AsyncSpade 的预测作为下一步可见方向，与只用历史窗口的方案对比。在固定量化位宽和固定选中 token 的条件下，用真实下一步 Query 评估输出误差。预测只覆盖短期需求，还需验证较晚的检索请求。这是后续实验设想。
