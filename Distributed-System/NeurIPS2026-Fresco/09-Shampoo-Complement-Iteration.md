# 09 · Shampoo 的正交补空间迭代

**Shampoo 可以做一次正交补修正。** 左侧预条件器把不同行耦合在一起，因此先按整层求一个精确步长。若整层共用一对左右因子，还有一个更直接的选择：只用右侧逆四次根求完整的约束最优解。

## 1. Shampoo 对应什么度量？

先考虑没有偏置、没有分块的一层。设 $G_t$ 为当前梯度，$s$ 为最近一次刷新逆四次根的时刻。按[本地 Shampoo 实现](compass/lib/optim/shampoo.py)，定义

$$
L=\left(\epsilon I+\sum_{j\le s}G_jG_j^\top\right)^{1/4},
\qquad
T=\left(\epsilon I+\sum_{j\le s}G_j^\top G_j\right)^{1/4}.
$$

缓存的 left_root 和 right_root 分别是 $L^{-1}$ 和 $T^{-1}$。含解耦权重衰减的候选增量为

$$
D_0=-\eta(L^{-1}G_tT^{-1}+\lambda W).
$$

冻结本步因子，线性预条件器 $\mathcal B(X)=L^{-1}XT^{-1}$ 对应的度量为 $\mathcal H(X)=LXT$。令 $E=D-D_0$，按[第 05 篇 6.5](05-Fresco-Constrained-Preconditioning.md)求解

$$
\min_{DQ=0}J(D)=\tfrac12\operatorname{tr}(E^\top LET).
$$

这里 $Q$ 的列为标准正交基，$P=QQ^\top$，$A=I-P$。$L,T$ 对称正定，所以 $\nabla_D J=L(D-D_0)T$。

## 2. 代入第 05 篇的一次迭代

从 $D_{\mathrm F}=D_0A$ 出发，将目标负梯度右乘 $A$，

$$
\begin{aligned}
R_0&=-L(D_{\mathrm F}-D_0)TA\\
&=LD_0PTA\\
&=(LD_0Q)(ATQ)^\top .
\end{aligned}
$$

若 $Q$ 只有 $k$ 列，最后一式只需对两个窄矩阵施加正四次根。注意这里用的是 $L,T$，直接乘缓存中的逆四次根会改变目标。

沿 $D_{\mathrm F}+\gamma R_0$ 展开，利用 $R_0A=R_0$，

$$
J(D_{\mathrm F}+\gamma R_0)-J(D_{\mathrm F})
=-\gamma\|R_0\|_F^2+\tfrac12\gamma^2\operatorname{tr}(R_0^\top LR_0T).
$$

对非零残差求导，得到

$$
\boxed{
\gamma=\frac{\|R_0\|_F^2}{\operatorname{tr}(R_0^\top LR_0T)},
\qquad D^{(1)}=D_{\mathrm F}+\gamma R_0.
}
$$

若 $R_0=0$ 则直接返回 $D_{\mathrm F}$。该步长沿整层方向最优。若希望逐行计算，可先将 $L$ 对角化并在其特征基中处理各行。

## 3. 为什么整层的精确解只需要右侧因子？

引入约束乘子 $\Lambda$。一阶条件为

$$
L(D_*-D_0)T+\Lambda Q^\top=0,\qquad D_*Q=0.
$$

左右分别乘 $L^{-1}$ 和 $T^{-1}$，再令 $C=L^{-1}\Lambda$，

$$
D_*=D_0-CQ^\top T^{-1},\qquad
C(Q^\top T^{-1}Q)=D_0Q.
$$

因此

$$
\boxed{
D_*=D_0-(D_0Q)(Q^\top T^{-1}Q)^{-1}Q^\top T^{-1}.
}
$$

左因子被吸收到乘子里，所有行共用同一个 $k\times k$ 系数矩阵。它仍通过 $D_0$ 影响结果。实际可复用缓存的右侧因子，对多个右端项做一次求解。

~~~python
B = block['right_root']             # T^{-1}
BQ = B @ Q
C = torch.linalg.solve(Q.T @ BQ, (D0 @ Q).T).T
D_star = D0 - C @ BQ.T
~~~

这里使用线性求解得到精确约束解。第 2 节是沿一个方向做一次修正，两者一般不同。尤其不能从精确解中左因子消去，推出第 2 节的梯度也能直接删去 $L$。

## 4. 当前仓库使用分块，怎样处理？

若矩阵超出 max_precond_dim，仓库给每个块独立维护因子。对输入矩阵 $X$ 的各块定义

$$
[\mathcal H(X)]_{ab}=L_{ab}X_{ab}T_{ab}.
$$

先对整层算 $D_0P$，分块施加度量，拼回整层后再右乘 $A$。全层的一次迭代为

$$
R_0=\mathcal H(D_0P)A,\qquad
\gamma=\frac{\|R_0\|_F^2}{\langle R_0,\mathcal H(R_0)\rangle_F}.
$$

列分块时，同一行的多个列块共同满足 $DQ=0$。把 $Q$ 按列块对应的输入维切开并分别强制每块贡献为零，会收紧约束。第 3 节的整层精确解不能直接逐块套用。

若含辅助 AdamW 偏置，可将偏置作为独立的对角度量块，再用增广输入做整层投影。需约定权重和偏置的相对度量尺度。

## 5. 计算代价与验证

一次迭代需要正四次根的作用。现有代码只缓存逆四次根。若要避免每步重新分解，可在刷新时复用同一次特征分解，额外缓存正四次根，这会增加显存。无分块时可优先比较第 3 节只用已有缓存的方案。

[数值检查](experiments/check_optimizer_metrics.py)分别验证整层与分块的残差、线搜索和前向约束，额外检查整层精确解满足一阶条件。脚本用线性求解恢复正四次根的作用，仅用于验证。

~~~bash
python experiments/check_optimizer_metrics.py
~~~
