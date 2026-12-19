# 07 · AdamW 的正交补空间迭代

**AdamW 可以直接用第 05 篇的逐行公式。** 每个权重坐标的尺度来自二阶矩。沿用 NAdamW 的实现时，候选更新交给 AdamW 计算，修正方向和精确线搜索的代码可以共用。

## 1. 从 AdamW 读出本步度量

设 $W\in\mathbb R^{m\times n}$。固定优化器第 $t$ 步更新后的一阶矩 $m_t$、二阶矩 $v_t$，令

$$
\widehat m_t=\frac{m_t}{1-\beta_1^t},\qquad
\widehat v_t=\frac{v_t}{1-\beta_2^t},\qquad
h=\sqrt{\widehat v_t}+\epsilon.
$$

以下 $\odot$ 和 $\oslash$ 分别表示逐元素乘法和除法。设学习率为 $\eta$，解耦权重衰减系数为 $\lambda$，则

$$
D_0=W_{\rm trial}-W=-\eta(\widehat m_t\oslash h+\lambda W).
$$

对第 $i$ 行，预条件器是 $B_i=\operatorname{diag}(1/h_i)$，对应的度量是 $H_i=B_i^{-1}=\operatorname{diag}(h_i)$。直接读出 $h_i$ 即可。实际使用 [COMPASS 的 AdamW](compass/lib/optim/base_optimizer.py) 时，取投影前的完整增量 $D_0$，从每个参数自己的 step 和 exp_avg_sq 取得 $h$。

## 2. 代入第 05 篇的一次迭代

设 $Q$ 为受保护输入的正交基，$P=QQ^\top$，$A=I-P$。要求 $DQ=0$。按[第 05 篇 6.5](05-Fresco-Constrained-Preconditioning.md)拟合实际候选增量，逐行最小化

$$
J_i(d_i)=\tfrac12(d_i-d_{0,i})H_i(d_i-d_{0,i})^\top .
$$

从 FRESCO 更新 $D_{\mathrm F}=D_0A$ 开始。对第 $i$ 行求负梯度并投到允许空间，

$$
\begin{aligned}
r_i&=(d_{0,i}-d_{0,i}A)H_iA\\
&=d_{0,i}PH_iA\\
&=\big[(d_{0,i}P)\odot h_i\big]A.
\end{aligned}
$$

将所有行堆叠，得到

$$
\boxed{R_0=\big[(D_0Q)Q^\top\odot h\big]A.}
$$

右乘 $A$ 可用 $Y-(YQ)Q^\top$ 完成。若每行的 $h_i$ 都是常数向量，则 $PH_iA=0$，该行没有修正。

## 3. 逐行精确线搜索

对非零 $r_i$，沿 $d_{\mathrm F,i}+\gamma_i r_i$ 展开目标，变化量为

$$
-\gamma_i\|r_i\|_2^2+\tfrac12\gamma_i^2\sum_j h_{ij}r_{ij}^2.
$$

对步长求导得

$$
\boxed{\gamma_i=\frac{\sum_j r_{ij}^2}{\sum_j h_{ij}r_{ij}^2},\qquad
D^{(1)}=D_{\mathrm F}+\operatorname{diag}(\gamma_i)R_0.}
$$

零残差行取 $\gamma_i=0$。由于 $AQ=0$，逐行缩放后仍满足 $D^{(1)}Q=0$。该步最小化固定方向上的加权距离，不保证模型损失下降。

## 4. 偏置与验证

[FRESCO](compass/lib/correctors/fresco.py) 对含偏置的线性层使用增广输入。把候选增量写成 $[D_{0,W},d_{0,b}]$，把尺度写成 $[h_W,h_b]$，再用增广空间的 $Q$ 执行上式。偏置应读取自己的二阶矩。

[数值检查](experiments/check_optimizer_metrics.py)使用真实 AdamW 状态及含偏置的线性层，核对自动微分给出的投影负梯度、逐行线搜索驻点和前向约束。运行方式为在本目录执行下列命令。

~~~bash
python experiments/check_optimizer_metrics.py
~~~
