# 10 · RMNP 的正交补空间迭代

**RMNP 是预条件方法。对纯权重矩阵，按行归一化对应左侧对角预条件器，FRESCO 在右侧投影。两者可以交换，所以第 05 篇的一步补偿恰好为零。** 若把单独采用 AdamW 的偏置拼进来，结论可能改变。

## 1. 从逐行归一化写出预条件器

按[当前 RMNP 实现](compass/lib/optim/rmnp.py)，记 $G$ 为梯度，$B$ 为动量缓冲，$\mu$ 为动量系数。先更新 $B\leftarrow\mu B+G$。启用 Nesterov 时令 $M=G+\mu B$，关闭时令 $M=B$。

对于 $m\times n$ 的权重矩阵，记 $m_i$ 为 $M$ 的第 $i$ 行。定义

$$
s_i=\max(\|m_i\|_2,\epsilon),\qquad
S=\operatorname{diag}(s_1,\ldots,s_m),\qquad
c=\sqrt{\max(1,m/n)}.
$$

那么逐行归一化就是

$$
\begin{aligned}
\operatorname{RowNorm}(M)&=S^{-1}M,\\
D_0&=-\eta(cS^{-1}M+\lambda W).
\end{aligned}
$$

冻结本步 $S$，把全层的形状系数 $c$ 计入有效步长，得到

$$
\boxed{\mathcal B(X)=S^{-1}X,\qquad\mathcal H(X)=SX.}
$$

等价地，用[第 05 篇](05-Fresco-Constrained-Preconditioning.md)的行向量写法，第 $i$ 行的预条件器为 $B_i=s_i^{-1}I_n$，度量为 $H_i=s_iI_n$。行与行的系数可以不同，同一行的所有列共享一个系数。

## 2. 直接代入第 05 篇的第一次迭代

设 $Q$ 为保护空间正交基，$P=QQ^\top$，$A=I-P$，$D_{\mathrm F}=D_0A$。固定实际候选增量，目标为

$$
J(D)=\tfrac12\sum_i s_i\|d_i-d_{0,i}\|_2^2,\qquad DQ=0.
$$

第 05 篇 6.5 的修正方向为

$$
\begin{aligned}
R_0&=\mathcal H(D_0-D_{\mathrm F})A\\
&=S(D_0P)A\\
&=SD_0(PA)=0.
\end{aligned}
$$

因 $s_i>0$，目标严格凸。可行点 $D_{\mathrm F}$ 的投影梯度已经为零，所以

$$
\boxed{D^{(1)}=D_*=D_{\mathrm F}=D_0A.}
$$

无需计算步长。此时精确线搜索分子和分母都为零。对任何候选增量该结论都成立，包括已经计入权重衰减的情况。数值实现可直接跳过纯权重修正。

## 3. 哪两个运算可以交换？

固定 $S$ 时，对任意 $X$ 有

$$
(S^{-1}X)A=S^{-1}(XA).
$$

但若先投影动量，再用投影后的动量重新计算行范数，预条件器本身也变了。对第 $i$ 行，

$$
\frac{m_iA}{\max(\|m_i\|_2,\epsilon)}
\quad\text{与}\quad
\frac{m_iA}{\max(\|m_iA\|_2,\epsilon)}
$$

一般不同。因此“先投影再重新归一化”仍值得单独研究，它改变了本步度量，不能视作上述固定度量的一次补偿。

## 4. 联合保护偏置时，为什么可能有修正？

[当前参数分组](compass/lib/optim/matrix.py)让隐藏权重走 RMNP，偏置走 AdamW。[FRESCO](compass/lib/correctors/fresco.py) 将它们拼成 $[W,b]$ 并对增广输入做一次投影。此处 $Q,P,A$ 的输入维变成 $n+1$。

设 $e$ 是最后一个坐标的单位列向量，$h_{b,i}$ 是为偏置选用的正度量。取第 $i$ 行的增广度量

$$
H_i=\operatorname{diag}(s_i,\ldots,s_i,h_{b,i})
=s_i I+(h_{b,i}-s_i)ee^\top.
$$

将它代入 $r_i=d_{0,i}PH_iA$，利用 $PA=0$ 得

$$
\boxed{r_i=(h_{b,i}-s_i)(d_{0,i}Pe)e^\top A.}
$$

只要权重与偏置尺度不同、$d_{0,i}Pe\ne0$ 且 $e^\top A\ne0$，就会出现非零补偿。沿此方向精确线搜索，

$$
\gamma_i=
\frac{\|r_i\|_2^2}
{s_i\|r_i\|_2^2+(h_{b,i}-s_i)(r_ie)^2},
\qquad
d_i^{(1)}=d_{\mathrm F,i}+\gamma_i r_i.
$$

零残差行保持原值。这里所有修正方向都平行于 $e^\top A$。对可行行向量 $u=uA$，有

$$
uH_iA=s_i u+(h_{b,i}-s_i)(ue)e^\top A.
$$

取 $u=e^\top A$ 可见它是受限度量的特征方向。于是非零残差时，一次精确线搜索就能达到这个增广目标的约束最优解。

## 5. 如何设计对照实验？

纯权重层可以当作零补偿对照。含偏置时，需要明确两组度量的相对尺度。这里选择 $s_i$ 与 AdamW 的 $\sqrt{\widehat v_{b,i}}+\epsilon_b$ 直接拼接。两种优化器的候选更新本身不能唯一确定这种相对尺度，调整它会改变补偿。

[数值检查](experiments/check_optimizer_metrics.py)使用实际 RMNP 动量，分别验证纯权重的零残差和含偏置的解析式。执行以下命令即可复核。

~~~bash
python experiments/check_optimizer_metrics.py
~~~
