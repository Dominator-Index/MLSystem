# 08 · SOAP 的正交补空间迭代

**SOAP 可以复用 AdamW 的逐行修正，计算要在 SOAP 的旋转坐标系内完成。** 权重增量和保护基必须一起换坐标。只旋转更新、沿用原来的保护基，会约束错误的输入方向。

## 1. 从 SOAP 读出预条件器

取无偏置线性层。令 $U,Z$ 分别为 [SOAP](compass/lib/optim/soap.py) 本次计算方向时使用的左右正交基。被跳过的轴用单位阵。记

$$
\widetilde X=U^\top XZ,\qquad X=U\widetilde X Z^\top.
$$

代码中的 $v_t$ 是旋转后梯度的二阶矩，$m_t$ 是原坐标系的一阶矩。令 $h=\sqrt{v_t}+\epsilon$，$c_t=\sqrt{1-\beta_2^t}/(1-\beta_1^t)$。计入解耦权重衰减后，

$$
D_0=-\eta\left[c_t U\big((U^\top m_t Z)\oslash h\big)Z^\top+\lambda W\right].
$$

将全层公用的正标量 $c_t$ 吸收到步长中。对应的预条件器和度量互逆，

$$
\begin{aligned}
\mathcal B(X)&=U\big[(U^\top XZ)\oslash h\big]Z^\top,\\
\mathcal H(X)&=U\big[(U^\top XZ)\odot h\big]Z^\top.
\end{aligned}
$$

记 $\langle X,Y\rangle_F=\operatorname{tr}(X^\top Y)$。按[第 05 篇 6.5](05-Fresco-Constrained-Preconditioning.md)，取 $E=D-D_0$，则

$$
J(D)=\tfrac12\langle E,\mathcal H(E)\rangle_F
=\tfrac12\sum_{ij} h_{ij}\widetilde E_{ij}^2.
$$

这说明原坐标系中的行会被 $U$ 混合，旋转后的行才可独立求步长。

## 2. 保护基如何变换？

原约束是 $DQ=0$。代入 $D=U\widetilde D Z^\top$ 并左乘 $U^\top$，

$$
DQ=0\iff \widetilde D\underbrace{Z^\top Q}_{\widetilde Q}=0.
$$

因此只用右基旋转输入方向。令 $A=I-QQ^\top$，则

$$
\widetilde A=I-\widetilde Q\widetilde Q^\top=Z^\top AZ,
\qquad U^\top(D_0A)Z=\widetilde D_0\widetilde A.
$$

也就是说，先得到 FRESCO 增量再换基，与在新坐标系中用 $\widetilde Q$ 投影给出相同的起点。

## 3. 在旋转坐标系内做一次修正

现在目标和约束都化成了[第 07 篇 AdamW](07-AdamW-Complement-Iteration.md)的形式。代入第 05 篇 6.1 和 6.3 的迭代式，

$$
\begin{aligned}
\widetilde D_{\mathrm F}&=\widetilde D_0\widetilde A,\\
\widetilde R_0&=\big[(\widetilde D_0-\widetilde D_{\mathrm F})\odot h\big]\widetilde A,\\
\gamma_i&=\frac{\sum_j\widetilde R_{0,ij}^2}
{\sum_j h_{ij}\widetilde R_{0,ij}^2}.
\end{aligned}
$$

零残差行取零步长。记 $\Gamma=\operatorname{diag}(\gamma_i)$，旋回原坐标，

$$
\boxed{D^{(1)}=D_0A+U(\Gamma\widetilde R_0)Z^\top.}
$$

因为 $\widetilde R_0\widetilde Q=0$，修正保持前向约束。通常不能把 $\Gamma$ 移到 $U$ 左侧。

## 4. 对照代码时要保存什么？

- 首个矩阵梯度只初始化基。后续步骤在计算方向后可能刷新基并重排二阶矩。应在刷新前固定本步的 $U,Z,h$，避免将新基用于旧方向。
- 若偏置由辅助 AdamW 更新，左旋转通常会耦合偏置的行。此时可在原坐标系将度量定义为 $\mathcal H_{\rm aug}([X,b])=[\mathcal H(X),h_b\odot b]$。两组度量需事先选定相对尺度。用增广的 $Q,A,D_0$ 计算 $R=\mathcal H_{\rm aug}(D_0QQ^\top)A$，取全层步长 $\gamma=\|R\|_F^2/\langle R,\mathcal H_{\rm aug}(R)\rangle_F$。零残差时跳过。该式避免了逐行可分的假设。

[数值检查](experiments/check_optimizer_metrics.py)对无偏置层验证换基前后残差相等、旋转坐标内逐行导数为零及前向约束。可在本目录运行以下命令。

~~~bash
python experiments/check_optimizer_metrics.py
~~~
