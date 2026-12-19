# NanoGPT-95M · Muon + AdamW · B 方案

在 OpenWebText 上按迭代次数对齐。GPU 1 运行 FRESCO，GPU 2 运行 COMPASS。每组单卡模拟 32 个逻辑阶段的异步 1F1B，两张卡均与其他任务共享。实验不测跨卡通信或端到端加速。

两组均使用 seed 0、20,000 次更新、每步 8 × 512 个 token、每阶段梯度裁剪阈值 1、保护秩比例 0.25、权重衰减 0.01。训练数据、验证数据和初始化权重的 SHA-256 见各组 hashes.json。

| 参数 | 优化器 | 峰值学习率 | 末步学习率 |
|---|---|---:|---:|
| 隐藏层矩阵 | Muon，Nesterov，动量 0.99，NS 5 次 | 2e-3 | 2e-4 |
| Embedding、LM head、偏置及其他向量 | AdamW，β₁ 0.9，β₂ 0.999 | 3e-4 | 3e-5 |

Muon 从 1e-7 线性预热 3,000 步，再余弦衰减。AdamW 全程为其 0.15 倍。train.csv 的 lr 与 aux_lr 分别记录这两个参数组的学习率。Muon 内部另有矩阵形状缩放。

[执行脚本](train.py)复用 [COMPASS](../../compass/) 的优化器、学习率调度和投影，提交见 [版本记录](code_version.txt)。单卡脚本独立处理在途批次和批量 QR。40 步短测使用正式学习率日程，末尾排空流水线并验证，检查项见 [check.py](check.py)。

[曲线](results/loss.pdf)和[摘要](results/summary.json)每分钟更新，按双方已完成的共同步数比较。每 2,000 步覆盖保存各自最新 weights.pt，结束后各验证 25 批。
