# Figure 2a · Fresco 与单步正交补迭代

[当前曲线](results/loss.png) · [PDF](results/loss.pdf) · [同一步数比较](results/summary.json) · [Fresco 原始 loss](results/fresco/train.csv) · [单步修正原始 loss](results/ortho/train.csv)

目标是复现 [论文 Figure 2a](https://arxiv.org/pdf/2611.11238#page=2) 的训练损失随步数变化的实验。只比较 Fresco 与加一次[正交补迭代](../../05-Fresco-Constrained-Preconditioning.md)的版本。横轴按最后一段看到的微批次编号计数，浅色为原始交叉熵，深色为偏差修正后的 EMA，衰减系数 0.97。下图为修正版减去 Fresco 的 EMA，负值表示修正版较低。图只画双方都已完成的步数。一个种子不能证明统计显著性。

## 配置

- 两个独立进程分别使用物理 GPU 6、7。各自按 32 个逻辑 Stage 的异步 1F1B 依赖执行，保留每段的前向图和在途激活，反向读本段当前权重。每轮先按每段延迟发起前向，然后回传最早的微批次。下一轮前向尚未启动，因而各段的更新可以在本轮反向完成后统一提交。各段独立裁剪梯度。没有跨卡通信，不比较壁钟时间。
- 官方代码版本 5733002。使用其模型模块、学习率函数、FrescoReference 输入摘要与子空间提取函数。为单卡实现重排执行与批量 QR。注意力采用 BF16 SDPA，线性计算允许 TF32，投影使用 FP32。自定义执行器未逐位对齐官方分布式引擎。
- OpenWebText 本地 80 个 Arrow 分片，按种子 42 划分 90% 训练和 10% 验证。GPT-2 tokenizer 从本地 GPT-2 XL 缓存读取。连续拼接，目标右移一个 token。模型种子 0，95,590,993 参数，8 × 512 tokens，20,000 步，验证 25 批。
- 保护预算比例 0.25，NAdamW 动量 0.99、0.999，权重衰减 0.01，clip 1，预热 3000 步至 3e-4，再余弦衰减至峰值的 10%。
- [train.py](train.py) 内 single_step 是两组间的算法改动。用偏差修正二阶矩平方根加 eps 作为对角度量，对被投影掉的增量按行计算一次正交补修正并精确线搜索，包含偏置。两组都不额外修改动量，也不缓存往期补偿。
- CSV 逐步追加。每 2000 步覆盖各自最新的 weights.pt，只保存权重，不能无损续训。plot.py --watch 每分钟刷新图表，两组完成验证后退出。

## 复跑

使用本机路径，训练输出目标需为空。数据已准备好时跳过 prepare.py。

~~~bash
python prepare.py
CUDA_VISIBLE_DEVICES=6 python -u train.py fresco &
CUDA_VISIBLE_DEVICES=7 python -u train.py ortho &
wait
python plot.py
~~~
