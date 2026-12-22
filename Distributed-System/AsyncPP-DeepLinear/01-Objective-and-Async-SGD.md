# 01 · Deep Linear Async PP：优化什么，loss 怎么定义

**模型和 loss 可以非常简单。异步不会改变目标函数，改变的是每次更新使用哪些版本的参数。** 第一版只用线性层、平方损失和无动量 SGD。

## 1. 模型：学习一个目标矩阵

给定目标矩阵 $A\in\mathbb R^{d_L\times d_0}$，数据由

$$
x\sim\mathcal D,\qquad y=Ax,\qquad \mathbb E[xx^\top]=I
$$

产生。没有标签噪声；输入二阶矩为单位矩阵，消除数据方向尺度的影响。

学生网络有 $L$ 层：

$$
\widehat y=f_W(x)=W_L\cdots W_1x.
$$

待优化变量是所有层的矩阵 $W=(W_1,\ldots,W_L)$，目标是让乘积 $W_L\cdots W_1$ 接近 $A$。不加 bias、激活、dropout、normalization、weight decay 或动量。

初始先一层对应一个 stage，即 $P=L$。以后再固定网络层数 $L$、改变 stage 数 $P$，避免混淆网络深度与流水线深度。

## 2. 总体目标函数

定义

$$
\min_{W_1,\ldots,W_L}\mathcal L(W),\qquad
\mathcal L(W)=\frac12\mathbb E_x\|W_L\cdots W_1x-Ax\|_2^2.
$$

由于 $\mathbb E[xx^\top]=I$，等价于

$$
\boxed{\mathcal L(W)=\frac12\|W_L\cdots W_1-A\|_F^2.}
$$

这是第一版研究所需的完整优化目标，不需要再额外定义一个“异步 loss”。若网络宽度足以表示 $A$，任何满足 $W_L\cdots W_1=A$ 的分解都是全局最优解。

这里网络对输入是线性的，但对所有层参数的联合依赖是矩阵乘积，所以优化问题仍然非凸。Deep linear 让梯度和版本误差容易写出来，不等于异步收敛自动成立。

## 3. 每个 microbatch 的 loss

第 $m$ 个 microbatch 有 $b$ 个样本，按列组成

$$
X_m=[x_{m,1},\ldots,x_{m,b}],\qquad Y_m=AX_m.
$$

它的标准样本损失是

$$
\ell_m(W)=\frac1{2b}\|W_L\cdots W_1X_m-Y_m\|_F^2.
$$

样本独立于所评价的固定参数时，$\mathbb E_m[\ell_m(W)]=\mathcal L(W)$，标准样本梯度也无偏。但异步执行中同一批次参与了系统历史，参数与历史数据可能相关；不能直接据此声称异步更新对当前参数无偏。

总体白化不要求每个 microbatch 自身满足 $X_mX_m^\top/b=I$。若希望完全消除采样噪声，可以重复使用一个满足该等式的固定 batch；此时应叫 deterministic/full-batch GD toy，而不是随机 SGD 实验。

## 4. 同步 SGD：所有层在同一个快照上求梯度

同一次前向中：

$$
H_0=X_m,\qquad H_l=W_l^tH_{l-1},\qquad R_m=H_L-Y_m.
$$

反向梯度为

$$
G_l^t=\frac1b(W_L^t\cdots W_{l+1}^t)^\top R_mH_{l-1}^\top.
$$

空乘积定义为单位矩阵。所有梯度计算完成后，更新

$$
W_l^{t+1}=W_l^t-\eta G_l^t.
$$

它是单一快照 $W^t$ 上的标准 SGD。若比较实际 flush-based PP 的多 microbatch 梯度累积，还需单独匹配 batch 与更新频率；这里先定义最简单的同步参考。

## 5. Async PP：loss 相同，但 microbatch 没有共同参数快照

为避免一开始引入复杂调度符号，对第 $m$ 个 microbatch 记：

- $W_l^{F,m}$：第 $l$ 层前向时读取的参数。
- $W_l^{B,m}$：第 $l$ 层反向传播输入误差时读取的参数。
- $W_l^{U,m}$：这一梯度提交更新之前，该层的当前参数。

上标 $F,B,U$ 是版本标签，不是矩阵幂。

### 前向与实际计算的训练 loss

$$
H_0^{(m)}=X_m,\qquad H_l^{(m)}=W_l^{F,m}H_{l-1}^{(m)},
$$

$$
R_m=H_L^{(m)}-Y_m,\qquad
\boxed{\ell_m^{\mathrm{pipe}}=\frac1{2b}\|R_m\|_F^2.}
$$

这是最后一个 stage 实际计算和记录的 microbatch loss。它在数学上等于 $\ell_m(W_1^{F,m},\ldots,W_L^{F,m})$，但这一组版本未必曾在系统中同时存在。

### 反向与实际更新

$$
E_L^{(m)}=R_m,\qquad E_{l-1}^{(m)}=(W_l^{B,m})^\top E_l^{(m)},
$$

$$
\boxed{G_l^{(m)}=\frac1bE_l^{(m)}(H_{l-1}^{(m)})^\top,\qquad
W_l^{\mathrm{new}}=W_l^{U,m}-\eta G_l^{(m)}.}
$$

**原始 Async PP / Current-backward** 规定：$W_l^{B,m}$ 取反向到达时的当前权重。各 stage 在本地 backward 完成后提交 step，不等待所有 stage 达到同一 microbatch 边界。

**Stashing** 规定：$W_l^{B,m}=W_l^{F,m}$，但仍更新到当前的 $W_l^{U,m}$。

前者的更新一般既不是当前参数梯度，也不是前向混合快照的梯度；后者是前向混合快照的梯度，但一般仍不是提交时的当前参数梯度。

这些公式还需要一个合法事件调度才能唯一确定执行过程。调度只决定版本标签何时更新，不改变第 2 节的学习目标。

## 6. 最简两层公式

令 $f(x)=VUx$。对一个 microbatch：

$$
H=U^{F}X,\qquad R=V^{F}H-Y.
$$

实际梯度和更新是

$$
G_V=\frac1bRH^\top,\qquad
G_U=\frac1b(V^{B})^\top RX^\top,
$$

$$
V^{\mathrm{new}}=V^U-\eta G_V,\qquad
U^{\mathrm{new}}=U^U-\eta G_U.
$$

这就是两层 deep linear Async SGD 的核心。与同步相比，只是 $F,B,U$ 三组版本不再相同；但正是这种差异，让更新不再是当前 loss 的梯度下降方向。

这里两条更新一般发生在不同事件时刻。最后一行不是要求同步提交；$V^U$ 与 $U^U$ 分别指各自更新前的参数。

## 7. 理论和实验到底观察什么

优化目标始终是

$$
\mathcal L(W)=\frac12\|W_L\cdots W_1-A\|_F^2.
$$

理论应分析当前参数沿异步递推能否降低这个目标、是否收敛，以及可用学习率怎样依赖调度和 stage 数。可以在任意事件边界对全系统的当前权重向量评价该目标；实验只需在固定检查点取得一致快照，不必为每次训练更新增加 barrier。

流水线在线记录的 $\ell_m^{\mathrm{pipe}}$ 使用混合前向版本，不应直接当作同一时刻的当前总体损失。建议分别记录：

| 量 | 含义 |
|---|---|
| 当前总体 loss $\mathcal L(W)$ | 学到的端到端矩阵离目标多远 |
| 流水线 microbatch loss $\ell_m^{\mathrm{pipe}}$ | 该微批实际经历的预测误差 |
| $\|G_l^{(m)}-\nabla_{W_l}\ell_m(W(U_l(m)^-))\|_F$ | 同一样本上，版本混用造成的当前梯度偏差 |

第一步先把以上模型研究清楚，不需要 FRESCO 投影或其他优化器。后续将投影作为新的更新规则加入，才可以讨论它改善哪一项、又限制了哪些更新方向。

详细的事件编号、两微批时间表和局部稳定性分析见 [02](02-Event-Model-and-Local-Stability.md)。

## 8. 优先分析的简化模型：采用 Basis Rotation 的 stage-dependent delay

Basis Rotation 正文与附录 E.1 将参数划分到 $K$ 个 stage，并设第 $k$ 个 stage 的延迟为 $K-k$。这提供了一个合理的理论起点：先研究明确的分块延迟 SGD，不必一开始展开全部事件。

为避免 $K$ 与 Key 混淆，也与本项目前文统一，这里仍用 $P$ 表示 stage 数：

$$
\boxed{\tau_k=P-k,\qquad k=1,\ldots,P.}
$$

延迟单位是抽象离散更新轮次，不是 GPU 的物理运行时长。最后一层 stage 的延迟为 0，第一层为 $P-1$。

令 $\theta_k$ 是 stage $k$ 内所有权重组成的参数块，$\theta^t=(\theta_1^t,\ldots,\theta_P^t)$。定义标准随机梯度序列

$$
g_k^s=\nabla_{\theta_k}\ell_s(\theta^s).
$$

然后每轮用不同年龄的梯度更新不同 stage：

$$
\boxed{\theta_k^{t+1}=\theta_k^t-\eta g_k^{t-\tau_k}.}
$$

为使初始化明确，可令所有负时间的参数等于 $\theta^0$；随机 microbatch 序列也应预先定义。第一版直接使用总体梯度，就没有负时间数据或采样噪声的额外问题：

$$
\boxed{\theta_k^{t+1}=\theta_k^t-\eta\nabla_{\theta_k}\mathcal L(\theta^{t-(P-k)}).}
$$

**注意这个抽象的具体含义：** stage $k$ 的梯度在完整旧快照 $\theta^{t-\tau_k}$ 上求值，而不仅仅把该 stage 的参数换成旧值。不同 stage 使用不同旧快照。它是一个完整、可独立分析的优化算法；与真实流水线混合版本计算是否一致，需要在后续对照，而不影响先研究该模型。

### 一层一个 stage：可以直接代入 deep linear 梯度

此时 $P=L$、$\theta_k=W_k$。令

$$
s_k=t-(L-k),\qquad R^s=W_L^s\cdots W_1^s-A.
$$

总体梯度版本变成

$$
\boxed{
W_k^{t+1}=W_k^t-\eta
(W_L^{s_k}\cdots W_{k+1}^{s_k})^\top
R^{s_k}
(W_{k-1}^{s_k}\cdots W_1^{s_k})^\top.
}
$$

空乘积为单位矩阵。目标仍然是 $\frac12\|W_L\cdots W_1-A\|_F^2$，没有另外引入 loss。

两层 $f(x)=VUx$ 时，$\tau_U=1$、$\tau_V=0$，于是

$$
U^{t+1}=U^t-\eta(V^{t-1})^\top(V^{t-1}U^{t-1}-A),
$$

$$
V^{t+1}=V^t-\eta(V^tU^t-A)(U^t)^\top.
$$

两式右端均读取更新轮开始时已有的状态；不要在第二式中提前使用 $U^{t+1}$。这就是可以优先研究的两-stage 确定性 toy。加入白化随机 microbatch 后，将每个总体梯度替换成其对应旧时刻的样本梯度，即得到分 stage 延迟 SGD。

因此后续推进顺序调整为：先研究上述 $\tau_k=P-k$ 模型的稳定性和收敛，再用第 5 节的精确版本公式检查真实 Async PP 与它的差异。不能把第 02 篇中的“所有参数共同延迟 $\tau$”特征根结论直接套到这里，因为本节各 block 的延迟不同。

来源：[Basis Rotation 论文](../ICML2026-BasisRotation/paper.pdf)，正文 stage-dependent delay 段落及附录 E.1 / Theorem E.6。该文分析的是 Adam 类更新；这里借用其延迟设定，将优化器简化为 SGD，并不直接继承其 Adam 收敛定理。
