# EchoKV · NeurIPS 2026

**EchoKV: Efficient KV Cache Compression via Similarity-Based Reconstruction**

- 作者：Shiyu Ji、Yixuan Wang、Yijun Liu、Qingfu Zhu、Wanxiang Che。
- 单位：Harbin Institute of Technology。
- 会议：NeurIPS 2026，已录用；arXiv v3 的 Comments 与论文首页均已注明。
- 归档版本：arXiv **2603.22910v3**，2026-11-03，26 页。
- [arXiv 页面](https://arxiv.org/abs/2603.22910v3) · [原始 PDF](https://arxiv.org/pdf/2603.22910v3) · [本地 PDF](paper.pdf) · [中文解读](analysis.md)
- [官方代码](https://github.com/noforit/EchoKV) · [本地代码入口](EchoKV)

## 01 核心思路

不修改原模型的 KV 投影，每组层保留首层的完整 KV，并保留其他层的一部分通道。需要计算注意力时，用独立训练的线性网络重建缺失部分。

它利用的是跨层、层内 KV 表示的相似性，不是预测未来 token 会关注哪里。短上下文可以直接走原始 FullKV 路径，显存不足时再将已有缓存转为压缩格式；丢弃部分只能近似重建，不是无损往返切换。

![EchoKV 官方方法概览](figures/overview.png)

## 02 代码归档

- 克隆位置：`/usr/data/EchoKV`。
- 本目录 `EchoKV` 为软链接。
- commit：`ed3eb9bb542dd7e052240098abcfbe1a0defe6e0`。

| 文件 | 用途 |
|---|---|
| `models/echo_mlp.py` | K/V 各自的线性重建网络 |
| `trainer.py` | KV-MSE / attention-output MSE 训练 |
| `experiments.py`、`EXPERIMENTS.md` | 主实验、消融与评测入口 |
| `inference_longbench.py`、`inference_ruler.py` | 两套质量评测 |
| `benchmarks/benchmark_switching.py` | 生成途中切换实验 |
| `benchmarks/benchmark_adaptive_workload.py` | 自适应负载实验 |

当前代码的主实验接口覆盖 Llama-3.1-8B、Mistral-7B-v0.3、Mistral-Small-24B；消融、Hybrid、切换实验接口主要针对 Llama。不能据此认为已适配 Qwen3。

此次完成下载、源码入口核对和阅读，未配置独立环境、训练预测器或复现实验。官方代码所需 JSON 配置与数据保留在外部仓库，阅读目录不增加 JSON/BibTeX。

## 03 阅读重点

1. 保留比例的定义：压缩区域的 KV 存储比例，不是包含权重、预测器与工作区的总显存比例。
2. 两阶段训练：先学重建 KV，再优化真实注意力输出；主配置 600 + 1,000 steps。
3. 切换的方向：已验证 FullKV → EchoKV；不是恢复被丢弃原始数值的可逆编码。
4. K/V 非对称性：这种重建方式对 Value 更有效，与“邻接 Key 更容易合并”并不矛盾。

相关：[AsymKV](../NeurIPS2025-AsymKV/README.md) · [AttentionPredictor](../NeurIPS2025-AttentionPredictor/README.md) · [TAPPA](../ICLR2026-TAPPA/README.md)。

归档日期：2026-12-20。方法图来自官方仓库 `assets/echokv_overview.png`。

PDF SHA-256：`c6a90018a33610d1aa402615456b57773ac5dddd9db8f0342f2a80c5f64855c7`。

[返回 KV Cache 索引](../README.md)
