# NAdamW · FRESCO 与 COMPASS 同种子对照

在 NanoGPT-95M（95,590,993 参数）上，比较同一保护基下的原始投影与一次正交补修正。两个进程分别使用 GPU 5（FRESCO）和 GPU 7（COMPASS）。共享 GPU 时只按迭代步对齐。

## 控制变量

- 两组均用 seed 0，分别固定 Python、NumPy 和 PyTorch。初始化权重和输入文件的 SHA-256 分别保存在每组的 hashes.json。
- 复用 Figure 2 的本地 OpenWebText 数据和单卡模拟 32 个逻辑阶段的 1F1B 调度。每次更新 8 × 512 个 token，模型无 dropout。FP32 权重，前向和反向允许 TF32，注意力用 BF16 SDPA，保护基与投影计算关闭 TF32。
- 学习率从 1e-7 线性预热 3000 步到 3e-4，再余弦衰减至 3e-5。NAdamW 使用默认 β₁ 0.99、β₂ 0.999、动量衰减 0.004、权重衰减 0.01。各阶段独立裁剪梯度，阈值 1。保护秩比例 0.25。
- [执行器](train.py)沿用 Figure 2 的在途摘要和批量 QR。通过本地 [COMPASS](../../compass/) 的优化器工厂和方法配置，调用仓库的 Projection.before 和对应方法的 _project。每次使用真实权重和偏置增量，包含权重衰减。区别于此前独立实现的 ortho，本次使用仓库中的投影及逐行修正代码。没有模拟跨卡通信。
- [版本](code_version.txt)记录本次使用的仓库提交。40 步短测分别在 GPU 6、7 上运行，包含排空、权重保存和 25 批验证。[检查脚本](check.py)核对短测结果。

## 输出

- [训练曲线与差值](results/loss.pdf)按两组均已完成的最晚步数对齐。下图为 COMPASS 减 FRESCO，负值表示 COMPASS 的 EMA 更低。每分钟刷新一次。
- [汇总](results/summary.json)记录进度、EMA、最近至多 500 步平均损失和完成后的验证损失。
- 每组单独保存 train.csv，训练结束后保存 validation.csv。每 2000 步覆盖该组的 weights.pt，仅含权重和步数，不能无损恢复优化器和在途状态。
- 用 bash run.sh 新目录名 20000 可复跑两组。默认输出 results 已被本次实验使用，不会覆盖。
