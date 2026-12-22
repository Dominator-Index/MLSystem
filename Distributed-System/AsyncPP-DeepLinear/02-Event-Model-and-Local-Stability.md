# 02 · Deep Linear Network 上的 Async Pipeline Parallelism：理论问题如何定义

本文是理论 formulation 草案，不是已完成的收敛定理。借用 ISIT/TIT 的标准 deep linear network、白化输入和平方损失设定；研究对象是 **异步流水线产生的跨层参数版本混用**，不预先限定为 Hessian 谱分叉问题。

## 1. 最核心的问题

同一个 microbatch 的前向依次经过多个 stage；反向到达这些 stage 时，各 stage 可能已经被其他 microbatch 更新。最后得到的更新，通常不等于某个共同旧参数快照上的梯度。

我们希望回答：

> 给定网络、stage 划分和异步调度，参数版本混用怎样改变训练动力学？它何时仍稳定、何时发生振荡或发散？保护前向激活能改变其中哪一部分？

第一阶段建议先研究 **局部稳定性与可用学习率**，再研究远离解时的误差累积和收敛。前者能明确定义和验证，不必一开始声称解决非凸全局收敛。

## 2. 基础模型：标准深线性回归

令网络深度为 $L$，无 bias、无激活、无 normalization：

$$
f_W(x)=W_LW_{L-1}\cdots W_1x,
\qquad W_l\in\mathbb R^{d_l\times d_{l-1}}.
$$

数据满足

$$
y=A_*x,\qquad \mathbb E[xx^\top]=I.
$$

于是总体损失为

$$
\mathcal L(W)=\frac12\mathbb E\|f_W(x)-A_*x\|_2^2
=\frac12\|W_L\cdots W_1-A_*\|_F^2.
$$

可以令 $A_*$ 为秩 $r$ 的矩阵，沿用 ISIT 的目标构造与平衡初始化。低秩不是定义 Async PP 的必要条件；第一轮应同时保留满秩、小维度实例，以避免把秩退化和流水线效应混在一起。

优化器先固定为无动量 SGD、常数学习率 $\eta$。Adam/NAdam、预条件器和随机梯度可以后续加入，不作为最初 formulation 的必需部分。

**网络深度与流水线深度分开记：** $L$ 是线性层数，$P$ 是 stage 数。将层划分为连续集合 $\mathcal I_1,\ldots,\mathcal I_P$。先用 $P=L$、一层一个 stage 写公式；之后固定 $L$ 改变 $P$，才能区分模型深度与调度深度。

## 3. 必须定义的三个“时刻”

用 $m$ 标记 microbatch。它携带

$$
X_m\in\mathbb R^{d_0\times b},\qquad Y_m=A_*X_m.
$$

对每层 $l$，记录：

- $F_l(m)$：该 microbatch 在此层执行前向的事件时刻。
- $B_l(m)$：执行反向的事件时刻。
- $U_l(m)$：由此 microbatch 引起的参数更新提交时刻。

$W_l(t)$ 表示事件 $t$ 之前可见的最新权重。每次本地计算视为原子的；消息发送后数值固定，直到接收者使用。先假设 FIFO、无丢弃、无重排、无重复更新。

还可以记录本地版本计数 $n_l(t)$。前向与反向版本分别是

$$
f_l(m)=n_l(F_l(m)),\qquad b_l(m)=n_l(B_l(m)).
$$

同一个 $m$ 的前向版本向量 $(f_1(m),\ldots,f_L(m))$ 不一定对应任何共同的全局训练步。**不能只写一个 $W^{t-\tau}$ 就认为已经描述了真实流水线。**

调度是模型的一部分。先固定一个合法的确定性 warm-up / steady-state / drain 调度，再由事件顺序得到延迟；不要直接预设“$P$ 个 stage 就一定有 $P-1$ 步延迟”。不同计时单位和调度会给出不同数字。

## 4. 前向、反向、更新的精确定义

### 4.1 前向：保存当时实际产生的激活

定义

$$
H_0^{(m)}=X_m,\qquad
H_l^{(m)}=W_l(F_l(m))H_{l-1}^{(m)}.
$$

最终输出和输出误差为

$$
\widehat Y_m=H_L^{(m)},\qquad E_L^{(m)}=H_L^{(m)}-Y_m.
$$

$H_l^{(m)}$ 和 $E_L^{(m)}$ 在相应事件生成后保持其数值。别的 microbatch 更新参数不会自动改写缓存激活或已发出的梯度消息。

### 4.2 反向：明确读取哪一版权重

用 $\widetilde W_l^{(m)}$ 表示此层反向计算 input-gradient 时读取的权重：

$$
E_{l-1}^{(m)}=(\widetilde W_l^{(m)})^\top E_l^{(m)},
\qquad
G_l^{(m)}=\frac1bE_l^{(m)}(H_{l-1}^{(m)})^\top.
$$

两个基线分别为：

$$
\widetilde W_l^{(m)}=
\begin{cases}
W_l(B_l(m)), &\text{Current-backward / Inconsistent},\\
W_l(F_l(m)), &\text{Weight stashing}.
\end{cases}
$$

对一层线性映射，参数梯度 $G_l$ 本身不显式乘本层 $W_l$；本层反向权重直接影响传给上游的 $E_{l-1}$。如果一个 stage 含多个线性层，其内部反向也必须按同一约定展开，不能忽略内部 Jacobian。

### 4.3 更新：提交到最新本地参数

普通异步 SGD 为

$$
W_l(U_l(m)^+)=W_l(U_l(m)^-)-\eta G_l^{(m)}.
$$

这里即使 stashing 使用旧权重计算反向，更新也通常加到当前权重，而不是覆盖回旧快照。若本地 backward 与 step 连续执行，可令二者之间没有其他本层更新事件。

这三个递推式加上调度，已经完整定义一个可模拟的 toy Async PP。

## 5. 两个 stage、两个 microbatch：究竟哪里混用了参数

设 $h=Ux$、$\widehat y=Vh$，目标为 $y$。初始参数为 $U^0,V^0$。以下给出一个合法事件序列，用于说明版本语义，不声称它是全部 1F1B 实现唯一的时间表。

| 时刻 | 上游 stage | 下游 stage |
|---|---|---|
| $t_1$ | A 前向：$h_A=U^0x_A$ | 等待 |
| $t_2$ | B 前向：$h_B=U^0x_B$ | A 前向：$r_A=V^0h_A-y_A$ |
| $t_3$ | 等待 A 的误差 | A 反向：$e_A=(V^0)^\top r_A$；随后更新到 $V^1$ |
| $t_4$ | A 更新：$U^1=U^0-\eta e_Ax_A^\top$ | B 前向：$r_B=V^1h_B-y_B$ |
| $t_5$ | 等待 B 的误差 | B 反向：$e_B=(V^1)^\top r_B$；随后更新到 $V^2$ |
| $t_6$ | B 更新：$U^2=U^1-\eta e_Bx_B^\top$ | 已是 $V^2$ |

对 B，上游实际使用

$$
G_U^{B}=(V^1)^\top(V^1U^0x_B-y_B)x_B^\top.
$$

但在 $t_6$ 的当前参数 $(U^1,V^2)$，重新前向/反向得到的是

$$
G_{U,\mathrm{fresh}}^{B}
=(V^2)^\top(V^2U^1x_B-y_B)x_B^\top.
$$

比较这两个量才是明确的“相对当前梯度的偏差”。已收到的 $e_B$ 不会自己变成 $(V^2)^\top$ 参与计算的结果。

这个两微批例子尚未让下游层在同一微批的前向和反向之间更新，所以它已经展示了 **更新时的陈旧性**，却不能用来声称观察到了全部 forward/backward version mismatch。要隔离后者，需要更长的在途队列或其他允许更新插入的合法调度。

## 6. 应比较什么：先分开梯度偏差的两个来源

对一个 microbatch，将它前向时各层实际使用的权重拼成一个混合快照：

$$
W^{F,m}=(W_1(F_1(m)),\ldots,W_L(F_L(m))).
$$

它虽然不一定曾同时存在于真实系统，但数学上仍是一组合法参数。令 $G_l^{\mathrm{stash},m}$ 为所有反向层也使用对应前向权重得到的梯度，则

$$
G_l^{\mathrm{stash},m}=\nabla_{W_l}\ell_m(W^{F,m}),
\qquad
\ell_m(W)=\frac1{2b}\|f_W(X_m)-Y_m\|_F^2.
$$

在更新事件 $u=U_l(m)$，有精确分解

$$
G_l^{\mathrm{async},m}-\nabla_{W_l}\ell_m(W(u^-))
=
\underbrace{G_l^{\mathrm{async},m}-G_l^{\mathrm{stash},m}}_{\text{反向权重版本差异}}
+
\underbrace{\nabla_{W_l}\ell_m(W^{F,m})-\nabla_{W_l}\ell_m(W(u^-))}_{\text{前向混合快照相对当前状态的陈旧性}}.
$$

这里所有项针对同一个 $X_m,Y_m$。若换成总体梯度，还会额外出现采样噪声，不能混在版本偏差里。

这个分解自然对应三类实验：原始 async、stashing、同步 fresh-gradient 参考。先把这三者分析清楚，再引入 FRESCO。

## 7. 第一条可以推进的理论主线：零训练误差解附近的动力学

### 7.1 为什么先在插值解附近展开

取满足 $W_L^*\cdots W_1^*=A_*$ 的参数 $W^*$。无噪声教师设定保证每个 microbatch 都有零残差，而不只是总体梯度为零。

将每层参数向量化为 $w_l$。对 microbatch $m$ 定义归一化残差和 Jacobian：

$$
r_m(W)=\frac{\operatorname{vec}(f_W(X_m)-Y_m)}{\sqrt b},
\qquad J_{l,m}^*=\left.\frac{\partial r_m}{\partial w_l^\top}\right|_{W=W^*}.
$$

固定调度、有限在途长度，并令分析窗口内所有参数版本相对 $W^*$ 的扰动均为 $O(\varepsilon)$。前向残差的一阶展开是

$$
r_m^{\mathrm{async}}
=\sum_{j=1}^L J_{j,m}^*\,\delta w_j(F_j(m))+O(\varepsilon^2).
$$

### 7.2 可直接推导的局部结论

在上述条件下，Current-backward 与 stashing 的参数梯度具有相同的一阶项：

$$
\operatorname{vec}(G_l^{(m)})
=(J_{l,m}^*)^\top\sum_{j=1}^LJ_{j,m}^*\delta w_j(F_j(m))
+O(\varepsilon^2).
$$

**推导依据：** 零残差解附近，输出残差为 $O(\varepsilon)$；反向权重版本之间造成的 Jacobian 差异也是 $O(\varepsilon)$。二者相乘才影响梯度，因此是二阶项。缓存输入相对解处的扰动乘误差，同样只进入二阶项。

这不表示 backward 版本差异总不重要。它说明：**在相同调度、相同基准解处，仅看一阶局部稳定性，可能无法区分 Current-backward 与 stashing。** 初始阶段、非零残差、噪声及二阶长期漂移均可能将两者分开。

这也是值得研究的明确分界：如果目标是解释远离解时的明显性能差异，就不能只给一个插值解附近的一阶特征值分析。

### 7.3 从调度导出带记忆的线性系统

以全局事件为时钟，设事件 $t$ 更新第 $l$ 层，使用微批 $m(t)$。一阶递推为

$$
\delta w_l(t+1)=\delta w_l(t)
-\eta(J_{l,m(t)}^*)^\top
\sum_jJ_{j,m(t)}^*\delta w_j(t-\tau_{lj}(t)),
$$

其他层在该事件保持不变。其中 $\tau_{lj}(t)=t-F_j(m(t))$，由调度日志得到；若一个 stage 联合更新多层，就把相应参数堆成一个 block。

将最近 $D+1$ 个参数状态堆叠为 $z_t$，$D$ 为最大事件延迟，则有

$$
z_{t+1}=\mathcal A_t(\eta)z_t.
$$

若 steady-state 调度和 microbatch 序列周期为 $T$，研究一个周期的矩阵

$$
\mathcal M(\eta)=\mathcal A_{T-1}(\eta)\cdots\mathcal A_0(\eta).
$$

应在影响输出的方向上分析其谱半径与稳定边界。深线性分解存在参数对称性和零曲率方向，不能要求完整参数空间总满足 $\rho(\mathcal M)<1$；不改变预测的中性方向可能有特征值 1。严格非线性结论还需说明所研究的不变子空间、解流形和高阶项控制。

随机 microbatch 或随机调度下，需要改成均方稳定性、随机矩阵乘积等分析；单个平均矩阵稳定通常不够。第一版先避免这个复杂度。

## 8. 一个能先算清楚的 benchmark：共同延迟模型

作为校验基线，可以先研究

$$
w_{t+1}=w_t-\eta\nabla\mathcal L(w_{t-\tau}).
$$

**这只是共同快照的延迟 GD，不自动等于真实 Async PP。** 它的作用是验证分析工具和刻画已知的延迟效应。

在解附近，Hessian 的正特征值 $\lambda$ 对应模态满足

$$
u_{t+1}=u_t-\eta\lambda u_{t-\tau}.
$$

特征多项式为

$$
z^{\tau+1}-z^\tau+\eta\lambda=0.
$$

固定整数 $\tau\ge0$、正 $\lambda$ 下，该标量模态的严格稳定区间为

$$
0<\eta\lambda<2\sin\!\left(\frac{\pi}{4\tau+2}\right).
$$

边界可令 $z=e^{i\omega}$ 求首次单位圆穿越：$\omega=\pi/(2\tau+1)$，对应幅值 $2\sin(\omega/2)$。这是一条延迟递推的基准结论，不应当作本工作的创新。

对于标量深线性网络 $f(x)=\prod_lw_l\,x$，目标 $a>0$、$\mathbb E[x^2]=1$，平衡解 $w_l^*=a^{1/L}$ 处唯一正 Hessian 特征值是

$$
\lambda_+=L a^{2-2/L}.
$$

于是共同延迟 benchmark 的正曲率方向满足

$$
\eta_{\mathrm{crit}}=
\frac{2\sin(\pi/(4\tau+2))}{L a^{2-2/L}}.
$$

当 $a=1$ 且 $\tau$ 较大时，阈值量级为 $1/(L\tau)$。只有在另行证明某个真实调度对应这样的延迟模型、且延迟随 $P$ 增长后，才能讨论类似 $1/(LP)$ 的结论；不能直接声称 Async PP 一定按此缩放。

## 9. FRESCO 放在哪里：它改变的是更新算子

在更新事件 $t$，令 $\mathcal F_l(t)$ 是第 $l$ 层仍需保护的在途微批。把其缓存输入拼起来：

$$
Z_l(t)=[H_{l-1}^{(m)}:m\in\mathcal F_l(t)].
$$

令 $Q_l(t)$ 为 $\operatorname{col}(Z_l(t))$ 的正交基。最初可研究精确投影版本：

$$
D_l=-\eta G_l,\qquad
\Delta W_l=D_l(I-Q_lQ_l^\top).
$$

于是有精确局部性质

$$
\Delta W_l Z_l=0.
$$

它保证本次更新不改变这些**固定输入**在本层的线性输出。它本身不声明跨 stage 的全部反向消息等于某个共同参数快照的重算结果。

随后再研究截断基 $Q_{l,k}$。此时

$$
\Delta W_lZ_l=D_l(I-Q_{l,k}Q_{l,k}^\top)Z_l,
$$

一般不为零。可把剩余输入能量、实际更新方向和最终梯度偏差连接起来，而不是只报告投影 rank。

在固定秩、子空间随参数平滑变化的局部邻域，零残差使投影器的变化乘零更新不产生一阶项，可以使用解处的投影器构造局部系统。但在 rank 改变或奇异值交叉处，需要另行处理，不能无条件对 SVD/投影求光滑导数。

### 一个必须避免的 toy 退化

若保护矩阵 $Z_l$ 已满行秩，则 $Q_lQ_l^\top=I$，精确投影后的所有更新均为零。

例如方形可逆层、全秩白化 batch 重复在途时，可能立刻出现这一情况。不能据此断言真实 FRESCO 无法训练，也不能拿标量模型验证投影收益：标量层只要保护一个非零输入，精确允许空间就已是零维。

因此建议：标量模型用于分析 **无投影 async 的稳定性**；矩阵模型、较小 microbatch 和受控保护 rank 用于研究 **FRESCO 的一致性—更新自由度折中**。白化总体分布可以保留，但每个 microbatch 不必自身满秩白化。

## 10. 推荐形成的研究问题，而不是提前宣布的结论

**问题 A：真实流水线与共同延迟 GD 的差别在哪里？** 从合法调度导出 $\tau_{lj}(t)$ 和周期算子，找出哪些结构使标量延迟理论失效。固定 $L$ 改变 $P$，观察稳定边界。

**问题 B：反向版本差异何时开始影响动力学？** 插值解附近一阶项相同，则应分析二阶项，或在非插值/有限残差状态下比较。研究它是否主要表现为参数平衡破坏、沿解流形漂移、或输出方向上的不稳定，不能预先认定。

**问题 C：保护前向时，收益与训练能力如何同时度量？** 同时记录 $\|\Delta W_lZ_l\|$、相对 fresh-gradient 偏差、保留更新比例，以及端到端损失。约束越强并不自动意味着收敛越快。

论文潜在主线可以是：**从事件级版本语义，推导深线性网络的异步局部动力学，再解释一致性控制改变了哪些稳定模态、付出了多少可学习方向。** 新颖性需要另做相关工作检索，本文不声称已证明新的普适定理。

## 11. 最小 toy 设计与 Fresco 接入位置

建议后续按三个层次推进，但本次只写 formulation：

| 层次 | 模型 / 数据 | 目的 |
|---|---|---|
| 标量 | $\prod_lw_l$、共同固定延迟 | 校验特征根与学习率阈值 |
| 确定性矩阵 | 小维度 deep linear、固定循环 microbatch、事件调度 | 验证精确版本递推和周期线性化 |
| Fresco runtime | 相同线性模块 / 数据 / SGD，真实 1F1B | 检查 toy 语义与运行时是否一致 |

每个运行至少记录：microbatch ID、F/B/update 事件、各层读取与提交版本、输入激活、使用梯度、相同样本的 fresh 梯度、损失。对比按每层完成的更新数或处理样本数，而不是不同调度下含义不同的“step”。

源码核对：

- `/usr/data/fresco/main.py`：连续 warm-up / 1F1B / drain；每次 backward 后执行 optimizer step，中间没有同步 flush。
- `/usr/data/fresco/configs.py`：`inconsistent` 对应 Current / Current / Base，`stashing` 对应 Current / Stash / Base，`fresco` 对应 Current / Current / Fresco。
- `/usr/data/fresco/references.py`：便于阅读的投影与在途输入摘要语义。
- `/usr/data/fresco/lib/models/build.py`：新增自定义无 bias 线性模型的入口之一。
- `/usr/data/fresco/lib/pipeline/setup.py`：当前 shape 配置面向 token IDs、embedding、vocabulary logits；线性回归需要独立的浮点输入/目标 shape 与平方损失，不能只把 GPT 模块名字替换掉。

先写独立、确定性、可检查的事件模拟器，再与 Fresco 的事件日志逐项对齐，会比直接在 CUDA graph 和分布式通信内部推导更清楚。本文没有修改原始 Fresco 或 ISIT/TIT 代码，也没有启动 GPU 实验。

## 12. 与现有材料的关系

- 标准 deep linear 设定：`ISIT2026-Depth/README.md`、`code/model_linear.py` 与 `TIT/templateArxiv.tex`。沿用模型，不把同步训练下的轨迹性质直接迁移到异步轨迹。
- Fresco 目录已有 [前向/反向问题笔记](../NeurIPS2026-Fresco/01-Fresco-Forward-Backward.md) 与 [流水线深度笔记](../NeurIPS2026-Fresco/02-Fresco-Pipeline-Depth.md)。本草案以显式参数版本为准，避免把“旧快照梯度”“当前梯度”和“合法链式法则计算”混成一个判断。
- FRESCO 正文：[paper.pdf](../NeurIPS2026-Fresco/paper.pdf)。理论理想的精确投影和代码中的截断谱摘要应分别标注。

编写日期：2026-12-22。
