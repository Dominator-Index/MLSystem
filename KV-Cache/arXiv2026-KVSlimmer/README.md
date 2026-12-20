# KVSlimmer · arXiv 2026

**KVSlimmer: Theoretical Insights and Practical Optimizations for Asymmetric KV Merging**

- 作者：Lianjun Liu、Hongli An、Weiqi Yan、Xin Du、Shengchuan Zhang、Huazhong Liu、Yunshan Zhong。
- 状态：arXiv 预印本；归档版本 v2，2026-03-08。当前核对的论文与官方 README 未标注已录用会议，因此按 `arXiv2026` 命名。
- [论文页面](https://arxiv.org/abs/2603.00907) · [固定版本 PDF](https://arxiv.org/pdf/2603.00907v2) · [本地 PDF](paper.pdf)
- [中文解读](analysis.md)：问题动机、AsymKV 到 KVSlimmer 的公式、实验与理论边界。
- [官方代码](https://github.com/lianjunl13-sudo/KVSlimmer) · [本地代码入口](KVSlimmer)

## 01 解决什么问题

相邻 Key 可能很相似，但 Value 携带的内容未必相似，不能简单用同一种平均操作合并 K 和 V。AsymKV 已采用不对称合并，但其 Key 合并权重依赖反向传播得到的曲率近似。KVSlimmer 引入相邻 Key 的耦合项，再利用经验角度关系，把合并权重写成仅依赖前向注意力、Value 和注意力输出的形式。

它属于 **KV 合并压缩**，与 DynamicKV 的“动态精度分配与恢复”是不同方向。

![官方方法示意图](figures/method.png)

图来自官方仓库 `assets/method.png`，对应论文的方法对比。图中的 “Exact Hessian” 是作者表述；中文解读第 5 节单独说明其成立范围。

## 02 主要结果

论文 Table 1 中，Llama3.1-8B-Instruct 的 LongBench 平均分从 AsymKV 的 43.12 提高到 44.04，Full Context 为 48.07。默认 chunk size 512 时，作者报告相对 AsymKV 平均延迟降低约 28%、峰值 GPU 显存降低约 29%。这不是相对完整 KV 的压缩率，也不是本地复现结果。

## 03 代码归档与可运行性

- 克隆路径：`/usr/data/KVSlimmer`。
- 本目录 `KVSlimmer` 为指向上述路径的软链接。
- 检查 commit：`cdb3daf7010c29b3319d83dd3b219dcc844309c1`。
- 仓库声明许可证：Apache-2.0；图像来源与许可见外部仓库。

**当前 checkout 不完整，不能直接复现实验。** `pred.py` 导入 `kvslimmer.cache.KVSlimmerCache` 与 `kvslimmer.patch.enable_kvslimmer_attention`，但此 commit 的 Git 文件树没有 `kvslimmer/` 包。已公开的内容包括 `pred.py`、`eval.py`、`metrics.py`、配置和说明。`setup.py` 的安装成功也不能补出缺失的算法模块。

未改写官方实现、未安装专用环境、未运行论文 benchmark。外部代码仓库内的 JSON 配置是程序运行文件，保留原样；阅读目录不额外生成 JSON/BibTeX 元数据。

## 04 归档校验

归档日期：2026-12-20。PDF 共 17 页，5,629,383 bytes。

```text
SHA-256: a927badd3af47d026a04407370cfe5559b6dc11489f5688501391f232577d683
```

[返回 KV Cache 索引](../README.md)
