# Async PP on Deep Linear Networks

独立研究目录。使用标准 deep linear network 和平方损失，研究异步流水线的参数版本混用、梯度偏差与训练稳定性。Fresco 是可借用的运行时和比较方法，不是基础模型的必要组成部分。

## 阅读顺序

1. [01 · 优化目标、loss 与 Async SGD](01-Objective-and-Async-SGD.md)：先明确到底在优化什么，以及同步/异步更新怎样不同。
2. [02 · 事件模型与局部稳定性](02-Event-Model-and-Local-Stability.md)：进一步形式化调度、版本、局部线性系统和 FRESCO 投影。

当前只有理论 formulation，未实现本项目的 toy simulator、未运行训练。

模型参考：`ISIT2026-Depth` 的标准 deep linear 设定。

运行时参考：`/usr/data/fresco`，通过相邻的 `NeurIPS2026-Fresco/fresco` 软链接访问。

优先起点：第 01 篇第 8 节采用 Basis Rotation 的 stage-dependent delay，设第 k 个 stage 的延迟为 P−k，先分析分块延迟 SGD；第 02 篇的事件模型用于后续核对真实流水线语义。
