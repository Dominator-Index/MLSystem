# One-Step Gradient Delay is Not a Barrier for Large-Scale Asynchronous Pipeline Parallel LLM Pretraining

Philip Zmushko, Egor Petrov, Nursultan Abdullaev, Mikhail Khrushchev, Samuel Horváth · ICML 2026

[本地 PDF](paper.pdf) · [ICML 论文集](https://proceedings.mlr.press/v306/zmushko26a.html) · [arXiv v1，36 页](https://arxiv.org/abs/2606.30634v1)

## 阅读重点

作者研究 PipeDream-2BW 中固定一步的梯度延迟，比较不同优化器对延迟的敏感性，并评估误差反馈（Error Feedback）能否进一步缩小与同步训练的差距。

- [Table 1](paper.pdf#page=4) 比较 10 种优化器。在 SmolLM-360M 上，相对各自同步基线，Muon、SOAP、NAdam 和 AdamW 的验证损失分别增加 0.012、0.027、0.043 和 0.278。表中测试的是 SOAP，未单列原版 Shampoo。
- [Figure 4](paper.pdf#page=5) 展示动量系数如何影响同步与异步训练的损失差距。
- [Figure 6](paper.pdf#page=9) 回到原始 PipeDream，比较 4、8、16 个阶段下的 Muon、SOAP 和 NAdam。此时延迟会随流水线深度变化，不能直接套用固定一步延迟的结论。

## 关联阅读

[Basis Rotation](../ICML2026-BasisRotation/README.md) 从优化器坐标系解释梯度延迟的影响。[FRESCO](../NeurIPS2026-Fresco/README.md) 研究如何约束参数更新来保护在途微批次的前向输出。比较这类方法时，可固定优化器和调度，单独测量投影与补偿的收益。
