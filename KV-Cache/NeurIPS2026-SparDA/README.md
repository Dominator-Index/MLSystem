# SparDA · Sparse Decoupled Attention for Efficient Long-Context LLM Inference

Yaosheng Fu 等 · NeurIPS 2026 Poster · arXiv 2606.04511v2

[本地 PDF](paper.pdf) · [arXiv](https://arxiv.org/abs/2606.04511) · [NeurIPS](https://neurips.cc/virtual/2026/poster/150897) · [OpenReview](https://openreview.net/forum?id=ebgCEX65Tc) · [代码](https://github.com/NVlabs/SparDA) · [索引](../README.md)

[本地源码](SparDA/) · [两阶段稀疏注意力实现](SparDA/infllmv2_cuda_impl/) · [InfLLM-V2 原版笔记](../ICLR2026-InfLLM-V2/README.md)

## 01 为什么稀疏注意力仍然会等 KV？

每步只读少量历史块可以减少注意力计算。但下一步可能访问其他块，所以系统仍需保留历史 KV。把它们卸载到 CPU 后，如果等到当前层产生 Query 才决定取哪些块，PCIe 传输就会阻塞这一层的计算。

## 02 提前一层发起预取

SparDA 在 Q、K、V 之外加入 Forecast 投影。用第 $l$ 层的输入预测第 $l+1$ 层要访问的 KV 块，提前启动 CPU 到 GPU 的传输。当前层继续执行，下一层拿到真实 Query 后在已选块上计算注意力。预测只用于选块。第 0 层没有前一层提供预测，因此在本层选择，解码时该层 KV 留在 GPU。

GQA 中每组 Query Head 共享一个 Forecast Head，减少 Prefill 阶段的重复打分。作者冻结基础模型，用模型自身的注意力信号训练新增投影。部署时需考虑训练适配成本和预测漏选的影响。

## 03 如何读加速数字

正文在 MiniCPM4.1-8B 上报告，和稀疏注意力卸载基线相比，Prefill 最高加速 1.25 倍，Decode 最高加速 1.7 倍。另一个 5.3 倍是相对不卸载的稀疏基线，包含显存释放后可以扩大 batch 的收益，不能解读为单请求延迟降低到原来的 1/5.3。

如果预取时间超过当前层可用于重叠的计算时间，下一层仍需等待。复现时应分别记录固定 batch 的延迟和最大可运行 batch 的吞吐。

## 04 与量化的关系

SparDA 决定从 CPU 搬哪些块，量化决定每块搬多少字节。可固定同一组块索引，用不同 KV 位宽测量传输等待，再让低精度表示参与选块，单独测量召回率变化。参见 [KV 量化中的零空间](../Null-Space-KV/01-Null-Space-KV-Quantization.md)。
