# 06 · 将第 05 篇的一次正交补空间迭代用于 Muon

## 1. 从第 05 篇 6.1 的通式开始

沿用[第 05 篇第 6.1 节](05-Fresco-Constrained-Preconditioning.md)的记号。$Q$ 是保护空间的标准正交基，$V$ 是正交补基，$A=VV^\top=I-QQ^\top$。把各行的 $g$ 记成矩阵 $G$，各行共用右侧度量 $H$。$D_0$ 是优化器提出的增量，$D^{(0)}$ 是投影后的迭代起点。二者相差一个右乘的 $A$。

$$
\begin{aligned}
D^{(0)}&=D_{\mathrm F}=D_0A,\\
R_t&=-(G+D^{(t)}H)A,\\
D^{(t+1)}&=D^{(t)}+\Gamma_tR_t.
\end{aligned}
$$

这里 $t$ 只计同一次优化器更新内的修正次数。$\Gamma_t$ 是各行步长组成的对角矩阵。只做一次修正时，取 $t=0$，得到

$$
R_0=-(G+D_0AH)A,\qquad D^{(1)}=D_0A+\Gamma_0R_0.
$$

## 2. 将 Muon 代入第一次迭代

设 $M$ 是送入正交化的动量矩阵，$\eta$ 含该层的步长缩放，先忽略权重衰减。对紧致奇异值分解 $M=U\Sigma Z^\top$，取

$$
O=UZ^\top,\qquad H=(M^\top M)^{1/2}=Z\Sigma Z^\top.
$$

由 $Z^\top Z=I$ 得 $OH=U\Sigma Z^\top=M$。因此选择 $D_0=-\eta O$ 和 $G=\eta M$ 时，满足第 05 篇的关系 $D_0H=-G$。逐行代入上面的 $R_0$，

$$
\begin{aligned}
R_0
&=-(G+D_0AH)A\\
&=-(\eta M-\eta OAH)A\\
&=-\eta(OH-OAH)A && (M=OH)\\
&=-\eta O(I-A)HA\\
&=-\eta OQQ^\top HA && (I-A=QQ^\top).
\end{aligned}
$$

代回 $D^{(1)}=D^{(0)}+\Gamma_0R_0$，

$$
\boxed{D^{(1)}=-\eta OA-\eta\Gamma_0 OQQ^\top HA.}
$$

### 用第 05 篇 6.5 推导同一个式子

> 实现中 $O$ 由 Newton–Schulz（NS）迭代近似得到，仍记为 $O$。此时不能直接用上面第三行的 $M=OH$。

固定实际增量 $D_0$，按第 05 篇第 6.5 节选择对称正定度量 $H$，在 $DQ=0$ 下最小化

$$
J(D)=\tfrac12\operatorname{tr}\!\left[(D-D_0)H(D-D_0)^\top\right].
$$

对 $D$ 求导得 $\nabla_D J=(D-D_0)H$。将负梯度右乘 $A$ 投到允许空间，再代入初始值，

$$
\begin{aligned}
R_0&=-\nabla_D J(D^{(0)})A\\
&=(D_0-D_0A)HA\\
&=D_0QQ^\top HA\\
&=-\eta OQQ^\top HA.
\end{aligned}
$$

两条推导得到相同形式。区别在于 6.1 中指定了 $G=\eta M$，而 6.5 展开目标后对应的线性项系数是 $-D_0H$。仅当 $D_0H=-\eta M$ 时，这两个线性项才相同。后文用 $O^\top M$ 计算度量作用，使用 NS 输出时将它视为选定的替代度量，线搜索要求该度量在修正方向上有正曲率。

## 3. 修正方向怎么计算？

利用 $U^\top U=I$，

$$
O^\top M=ZU^\top U\Sigma Z^\top=Z\Sigma Z^\top=H.
$$

先将第 2 节的残差写成两个窄矩阵的乘积。由于 $H$ 和 $A$ 都对称，

$$
R_0=(-\eta OQ)(AHQ)^\top.
$$

记 $C=-\eta OQ$，$L=AHQ$。代入 $H=O^\top M$ 并展开 $A$，

$$
\begin{aligned}
C&=-\eta OQ &&\in\mathbb R^{m\times k},\\
S&=O^\top(MQ) &&\in\mathbb R^{n\times k},\\
L&=S-Q(Q^\top S) &&\in\mathbb R^{n\times k}.
\end{aligned}
$$

因此

$$
\boxed{D_{\mathrm F}=-\eta O-CQ^\top,\qquad R_0=CL^\top.}
$$

计算 $S$ 时先算 $MQ$，再左乘 $O^\top$。这样就绕开了完整的 $n\times n$ 矩阵 $H$。

## 4. 一次迭代的步长怎么计算？

记 $c_i$ 为 $C$ 的第 $i$ 行。将 $r_i=c_iL^\top$ 代入第 05 篇 6.3 的逐行精确线搜索公式，

$$
\begin{aligned}
\gamma_i
&=\frac{c_iL^\top Lc_i^\top}{c_iL^\top HLc_i^\top}\\
&=\frac{c_i(L^\top L)c_i^\top}{c_i(OL)^\top(ML)c_i^\top}.
\end{aligned}
$$

整层只需计算两个共享的 $k\times k$ 矩阵，

$$
B=L^\top L,\qquad K=(OL)^\top(ML).
$$

于是一次迭代的最终结果为

$$
\boxed{
\gamma_i=\frac{c_iBc_i^\top}{c_iKc_i^\top},
\qquad
D^{(1)}=-\eta O-CQ^\top+(\Gamma_0 C)L^\top.
}
$$

若 $r_i=0$，取 $\gamma_i=0$。令 $\Gamma_0=\operatorname{diag}(\gamma_1,\ldots,\gamma_m)$。每行只需一次标量除法。**整个修正过程无需矩阵求逆，也无需显式构造 $H$ 或 $V$。**

若 $M$ 列不满秩，可按第 05 篇第 6.5 节固定候选增量 $D_0$，把衡量更新偏差的度量改为 $H+\lambda I$，其中 $\lambda>0$。由于 $AQ=0$，$L$ 保持不变，步长分母中的 $K$ 改为 $K+\lambda B$。

## 5. 与代码对应

以下代码从已得到的 $M$ 和 $O$ 开始。若候选更新包含权重衰减，按第 05 篇第 6.5 节用完整增量替换代码首行的 $D_0$。

~~~python
D0 = -eta * O
C = D0 @ Q
D_fresco = D0 - C @ Q.T

S = O.T @ (M @ Q)
L = S - Q @ (Q.T @ S)

B = L.T @ L
K = (O @ L).T @ (M @ L) + ridge * B
num = ((C @ B) * C).sum(dim=1, keepdim=True)
den = ((C @ K) * C).sum(dim=1, keepdim=True)
gamma = torch.zeros_like(num)
valid = den > 0
gamma[valid] = num[valid] / den[valid]

D1 = D_fresco + (gamma * C) @ L.T
~~~

复用 FRESCO 的 $C$ 后，主要新增乘法为 $MQ$、$O^\top(MQ)$、$OL$、$ML$ 和 $(\Gamma_0 C)L^\top$。计入小矩阵乘法，总额外复杂度为 $O(mnk+(m+n)k^2)$。当 $k\ll\min(m,n)$ 时，主项为 $O(mnk)$。

[数值检查脚本](experiments/check_muon_complement.py)中标记为 polar 的测试用显式构造的 $H$ 核对上述一次迭代。
