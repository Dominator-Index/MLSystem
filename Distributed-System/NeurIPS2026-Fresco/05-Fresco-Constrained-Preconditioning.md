# 05 · Fresco 的投影与约束空间预条件

给定相同的梯度 $g$、度量 $H$ 和允许更新空间的正交基 $V$，我们比较两个方向：

$$
\begin{aligned}
d_{\mathrm F}&=-gH^{-1}VV^\top,\\
d_*&=-gV(V^\top HV)^{-1}V^\top.
\end{aligned}
$$

两者都满足前向保护约束。区别在于 **Fresco 在全空间中求解，再投影更新量。约束预条件先把优化问题限制在允许空间，再求解。** 下面推导两者的差何时出现，以及这个差对局部优化目标有什么影响。

## 1. 从前向等价得到允许更新空间

取线性层的一行权重 $w\in\mathbb R^{1\times n}$。把需要保护的输入按列组成 $X$，记参数增量为 $d$。前向等价要求

$$
(w+d)X=wX\quad\Longleftrightarrow\quad dX=0.
$$

令 $Q\in\mathbb R^{n\times k}$ 为 $\operatorname{col}(X)$ 的正交基，$V\in\mathbb R^{n\times(n-k)}$ 为其正交补基。于是

$$
Q^\top Q=I,\qquad V^\top V=I,\qquad V^\top Q=0,\qquad QQ^\top+VV^\top=I.
$$

下文用 $P=QQ^\top$ 表示保护空间的投影，用 $A=VV^\top$ 表示允许更新空间的投影。因此

$$
\boxed{dX=0\iff dQ=0\iff d=dA\iff d=zV^\top,\quad z=dV.}
$$

这里 $z$ 是更新量在允许空间中的坐标。只要在这个坐标系中求解，无论 $z$ 取何值，映射回去都满足 $dQ=zV^\top Q=0$。

若 Fresco 只保留部分奇异方向，则 $Q$ 只张成所选子空间。下文仍保证 $dQ=0$，对完整 $X$ 的等价性则取决于截断误差。

## 2. Fresco 在全空间求解后做欧氏投影

记当前梯度为行向量 $g$，取固定的对称正定度量 $H$，将步长吸收到 $H$ 中。预条件器为 $H^{-1}$。考虑局部二次模型

$$
\phi(d)=gd^\top+\frac12dHd^\top.
$$

暂时去掉保护约束，令 $\nabla_d\phi=g+dH=0$，得到优化器的候选更新

$$
d_0=-gH^{-1}.
$$

Fresco 选择与 $d_0$ 欧氏距离最近的可行增量。由于 $d_0P$ 与 $d_0A$ 正交，且可行的 $d$ 满足 $d=dA$，有

$$
\|d-d_0\|_2^2=\|d-d_0A\|_2^2+\|d_0P\|_2^2.
$$

右侧后一项与 $d$ 无关，所以

$$
\boxed{
d_{\mathrm F}=\arg\min_{dQ=0}\frac12\|d-d_0\|_2^2
=d_0A=-gH^{-1}VV^\top.
}
$$

直接检查 $d_{\mathrm F}Q=0$。这已经满足前向保护。接下来的问题是，$d_{\mathrm F}$ 是否也最小化原来的 $\phi$？

## 3. 约束预条件直接最小化原来的二次模型

把 $d=zV^\top$ 代入 $\phi$，得到

$$
\phi(zV^\top)=(gV)z^\top+\frac12z(V^\top HV)z^\top.
$$

在允许空间中，梯度坐标为 $gV$，度量为 $H_V=V^\top HV$。因为 $H$ 正定且 $V$ 列正交，对任意非零 $z$ 有

$$
zH_Vz^\top=(zV^\top)H(zV^\top)^\top>0.
$$

因此只需解下列线性方程：

$$
\begin{aligned}
\nabla_z\phi&=gV+zH_V=0,\\
z_*&=-gV(V^\top HV)^{-1},\\
d_*&=-gV(V^\top HV)^{-1}V^\top.
\end{aligned}
$$

若允许空间为空，唯一可行的增量为零。下文假设允许空间非空。

### 为什么这里要用加权投影？

由 $g=-d_0H$ 配方得到

$$
\phi(d)=\frac12(d-d_0)H(d-d_0)^\top-\frac12d_0Hd_0^\top.
$$

因此，直接在允许空间中最小化 $\phi$，等价于用 $H$ 衡量修正候选更新的代价：

$$
\begin{aligned}
d_{\mathrm F}&=\arg\min_{dQ=0}\|d-d_0\|_2^2,\\
d_*&=\arg\min_{dQ=0}\|d-d_0\|_H^2,\qquad \|u\|_H^2=uHu^\top.
\end{aligned}
$$

**约束相同，最小化的距离不同。** 如果只要求保护前向结果，Fresco 已经满足要求。若还要求在指定的二次模型下取得最优可行更新，才需要考虑 $d_*$。

## 4. 两种方向何时不同？

### 4.1 检查 Fresco 是否满足约束最优性条件

一个可行更新 $d$ 是最优解，当且仅当沿所有允许方向的一阶导数都为零，即

$$
(g+dH)V=0.
$$

代入 $d_{\mathrm F}=d_0A$ 和 $g=-d_0H$：

$$
\begin{aligned}
(g+d_{\mathrm F}H)V
&=(-d_0H+d_0AH)V\\
&=-d_0PHV\\
&=-(d_0Q)(Q^\top HV).
\end{aligned}
$$

这里 $d_0Q$ 是被 Fresco 截掉的更新坐标，$Q^\top HV$ 描述度量 $H$ 下保护空间与允许空间之间的耦合。于是

$$
\boxed{d_{\mathrm F}=d_*\iff (d_0Q)(Q^\top HV)=0.}
$$

对当前更新，只要上式的乘积为零即可。若希望对任意梯度都成立，则需要 $Q^\top HV=0$，也就是 $H$ 在基 $[Q,V]$ 下分块对角。

### 4.2 从最优性残差直接推出补偿量

令 $d_*=d_{\mathrm F}+\tau$。两个方向都可行，因此令 $\tau=cV^\top$。代入最优性条件：

$$
\begin{aligned}
0&=(g+d_{\mathrm F}H)V+c(V^\top HV),\\
c(V^\top HV)&=(d_0Q)(Q^\top HV).
\end{aligned}
$$

所以

$$
\boxed{\tau=(d_0Q)(Q^\top HV)(V^\top HV)^{-1}V^\top.}
$$

从左到右，先取出被截掉的坐标，再用交叉块把它对允许方向的影响算出来，最后在允许空间内求解并映射回原空间。由于 $V^\top Q=0$，补偿本身满足 $\tau Q=0$。

补偿对这个二次目标的收益也可精确写出。利用 $(g+d_*H)V=0$ 和 $\tau=cV^\top$，展开 $\phi(d_*-\tau)$ 得

$$
\boxed{\phi(d_{\mathrm F})-\phi(d_*)=\tfrac12\tau H\tau^\top\ge 0.}
$$

这个不等式只针对所选的局部模型。它不能保证真实训练损失或验证误差一定降低。

### 4.3 为什么不能简单交换投影和预条件？

若直接交换，得到 $d_{\mathrm{swap}}=-gAH^{-1}$。检查约束：

$$
d_{\mathrm{swap}}Q=-(gV)(V^\top H^{-1}Q).
$$

只要右侧非零，就会改变受保护的前向输出。两种顺序的差 $-g(H^{-1}A-AH^{-1})$ 因此不能直接当成可行补偿。

即使在最后再补一次投影，得到的也是

$$
d_{\mathrm{twice}}=-gAH^{-1}A=-gV(V^\top H^{-1}V)V^\top.
$$

它满足约束，但一般有

$$
V^\top H^{-1}V\ne(V^\top HV)^{-1}.
$$

前者先在全空间求逆，再限制到允许空间。后者先把度量限制到允许空间，再求逆。这就是约束预条件与简单调整执行顺序的区别。

## 5. 不显式构造正交补，直接推导补偿量

当 $k\ll n$，构造 $V$ 的代价很大。可以使用已有的 $Q$，通过拉格朗日乘子求解：

$$
\mathcal L(d,\lambda)=gd^\top+\tfrac12dHd^\top+dQ\lambda.
$$

一阶条件为 $g+dH+\lambda^\top Q^\top=0$。右乘 $H^{-1}Q$，再用 $dQ=0$ 消去 $d$，得到

$$
\lambda^\top=-gH^{-1}Q(Q^\top H^{-1}Q)^{-1}.
$$

代回后得到

$$
\boxed{d_*=-gB+gBQ(Q^\top BQ)^{-1}Q^\top B.}
$$

在这个模型下，Fresco 得到 $d_{\rm F}=-gB+gBQQ^\top$。因此真正可以加到 Fresco 上的补偿量是两个**都可行**的更新之差：

$$
\boxed{
\tau=d_*-d_{\rm F}
=gBQ\left[(Q^\top BQ)^{-1}Q^\top B-Q^\top\right].
}
$$

括号右乘 $Q$ 得到 $I-I=0$，因此 $\tau Q=0$。实现时应求解 $k\times k$ 线性方程，不必显式计算矩阵逆。

## 6. 正交补空间迭代：从 Fresco 出发，逐步逼近约束解

第 5 节的精确解需要求解系数矩阵为 $Q^\top BQ$ 的线性方程组。若每行权重的预条件器不同，就要分别求解。这里换一种计算方式：**保留每行原有的度量，从已经满足约束的 Fresco 更新出发，每次只沿允许方向修正。** 提前停止也能保住选定的前向子空间。

下标 $t$ 表示同一次优化器更新内部的迭代。整个过程中 $Q,H,d_0$ 固定，$d_0$ 是优化器提出的未投影增量，$d^{(0)}$ 是投影后的迭代起点。

### 6.1 从允许空间的坐标推导迭代式

沿用第 3 节的参数化 $d=zV^\top$。令 $H_V=V^\top HV$。在允许空间中求解

$$
\min_z\ \psi(z)=(gV)z^\top+\tfrac12 zH_Vz^\top.
$$

对 $z$ 做梯度下降：

$$
z^{(t+1)}=z^{(t)}-\gamma_t\bigl(gV+z^{(t)}H_V\bigr).
$$

右乘 $V^\top$，代入 $d^{(t)}=z^{(t)}V^\top$ 和 $A=VV^\top=I-QQ^\top$，得到

$$
\begin{aligned}
d^{(0)}&=d_{\mathrm F}=d_0A,\\
R_t&=-(g+d^{(t)}H)A,\\
d^{(t+1)}&=d^{(t)}+\gamma_tR_t.
\end{aligned}
$$

$R_t$ 是当前二次模型的负梯度在允许空间上的投影。实现时，只要对任意行向量 $u$ 计算 $uA=u-(uQ)Q^\top$，无需显式构造 $V$ 或 $A$。

因为 $AQ=0$，每次修正都有 $R_tQ=0$。从 $d^{(0)}Q=0$ 出发，

$$
d^{(t+1)}Q=d^{(t)}Q+\gamma_tR_tQ=0.
$$

**步长决定向最优解靠近多少，投影决定是否满足约束。** 两者可以分开检查。当 $R_t=0$ 时，第 4.1 节的一阶条件成立，此时 $d^{(t)}=d_*$。

### 6.2 只迭代一次，补偿量是什么？

利用 $g=-d_0H$ 和 $P=QQ^\top$，代入初始更新：

$$
\begin{aligned}
R_0
&=-(g+d_0AH)A\\
&=d_0(I-A)HA\\
&=d_0PHA.
\end{aligned}
$$

因此，在原始 Fresco 的增量上只需再加一项：

$$
\boxed{d^{(1)}=d_{\mathrm F}+\underbrace{\gamma_0\,d_0QQ^\top H(I-QQ^\top)}_{\tau_{\mathrm{one}}}.}
$$

从左向右读，$d_0P$ 是被 Fresco 截掉的部分，乘 $H$ 计算它对局部模型梯度的影响，再乘 $A$ 只保留允许方向的分量。若直接把截掉的部分重新投影，$d_0PA=0$。中间的 $H$ 使跨空间耦合有机会产生非零修正。

与第 4.2 节的精确补偿并排比较：

$$
\begin{aligned}
\tau_{\mathrm{exact}}&=(d_0Q)(Q^\top HV)(V^\top HV)^{-1}V^\top,\\
\tau_{\mathrm{one}}&=(d_0Q)(Q^\top HV)(\gamma_0 I)V^\top.
\end{aligned}
$$

这里的标量闭合发生在**允许空间内的逆算子**上。实际计算 $R_0$ 时仍然使用完整的逐坐标度量 $H$，无需把 $B=H^{-1}$ 改成标量矩阵。若 $Q^\top HV=0$，两项都为零，原始 Fresco 已经最优。

### 6.3 用精确线搜索选步长

固定本轮方向 $R_t$。由于 $A$ 是正交投影，$R_tA=R_t$，故 $(g+d^{(t)}H)R_t^\top=-\|R_t\|_2^2$。沿该方向展开目标：

$$
\phi(d^{(t)}+\gamma R_t)
=\phi(d^{(t)})-\gamma\|R_t\|_2^2
+\tfrac12\gamma^2 R_tHR_t^\top.
$$

若 $R_t=0$，直接停止。否则 $H$ 正定，分母严格为正，求导得

$$
\boxed{\gamma_t^*=\frac{\|R_t\|_2^2}{R_tHR_t^\top}.}
$$

代回原式：

$$
\phi(d^{(t)})-\phi(d^{(t+1)})
=\frac{\|R_t\|_2^4}{2R_tHR_t^\top}>0.
$$

因此每次非零修正都降低固定的二次目标。精确线搜索只保证在当前方向上最优。若 $R_tV$ 是 $H_V$ 的特征方向，一步就能到达约束解。一般需要多步。固定正定度量下，该迭代等价于在允许空间做最速下降，收敛速度受 $H_V$ 的条件数影响。

### 6.4 在 Fresco 现有实现里复用哪些量？

[官方 Projection.after](https://github.com/LOG-postech/fresco/blob/5733002/lib/correctors/fresco.py#L88-L96) 已经计算了 $D=d_0Q$。按行记 $u=DQ^\top$，它正是原始代码从候选权重中减去的量。因此仅做一次补偿时，直接复用 $u$ 即可：

$$
R_0=uH-(uHQ)Q^\top,\qquad
w_{\mathrm{new}}=\widetilde w-u+\gamma_0^*R_0.
$$

其中 $\widetilde w=w+d_0$ 是基础优化器更新后、Fresco 投影前的权重。对 Adam 类对角度量，把各行 $H_i$ 的对角元素排成矩阵 $h$。以下伪代码同时处理所有行，每行独立选步长。存在偏置时，使用与 $Q$ 一致的增广权重和度量。

~~~python
# W_trial 为基础优化器写入的候选权重，D 已由 Fresco 计算
removed = D @ Q.T
W_fresco = W_trial - removed

weighted = removed * h
R = weighted - (weighted @ Q) @ Q.T
energy = R.square().sum(dim=-1, keepdim=True)
curvature = (R.square() * h).sum(dim=-1, keepdim=True)

gamma = torch.zeros_like(energy)
active = energy > tol_sq
gamma[active] = energy[active] / curvature[active]
W_new = W_fresco + gamma * R
~~~

这里 $h$ 存的是度量 $H_i$ 的对角元素。若已有的是预条件器 $B_i$ 的对角元素，需要逐元素取倒数。阈值用于跳过浮点误差产生的极小残差。实际计算可用 FP32 做投影与归约。

对 $m\times n$ 的权重和 $n\times k$ 的保护基，一次修正额外需要两次矩阵乘法以及逐元素计算和逐行归约，时间复杂度为 $O(mnk+mn)$。不必构造每行的 $k\times k$ 系数矩阵。相同的渐近复杂度不代表相同的实际运行时间。

### 6.5 基础优化器含动量时，如何继续迭代？

若实际增量 $d_0$ 来自 NAdamW，可以直接选择拟合候选更新的目标

$$
J(d)=\tfrac12\|d-d_0\|_H^2.
$$

此时每轮使用 $R_t=(d_0-d^{(t)})HA$，不需要用当前原始梯度重新构造动量。初始化后也可以只递推残差：

$$
R_{t+1}=R_t-\gamma_t(R_tH)A.
$$

首步仍为 $R_0=d_0PHA$，步长公式不变。此时单调下降的是 $J$，即实际候选增量与可行增量之间的加权距离。它不保证训练损失或验证误差下降。

## 7. 与 OrthVMS、ENGINE 和第 04 篇的关系

- [OrthVMS 的正交分解](../../../ICLR2027-OrthVMS/sections/04-preliminaries.tex) 区分投影空间与正交补。这里也按两个正交空间拆分，但 Fresco 对写入方向有硬约束。补偿本身必须满足 $\tau Q=0$。
- [ENGINE 的 VMS-EO](../../../NeurIPS2026-ENGINE/Sections/method.tex) 比较先在全空间预条件再限制，与先限制再在子空间求解之间的差。这里从 Fresco 出发朝约束解修正，所以采用“约束解减 Fresco 解”的符号。
- [第 04 篇第 4 节](04-VMS-Compensation.md) 从最近可行增量出发，给出 $C=DPHA(AHA)^\dagger$。代入 $D=-gH^{-1}$ 就得到这里的 $\tau$。两者是同一个加权投影的不同写法，不能叠加两次。

## 8. 能否直接用于官方 NAdamW？

[官方优化器](https://github.com/LOG-postech/fresco/blob/5733002/lib/optim/base_optimizer.py#L39-L49) 用 NAdam 和解耦权重衰减。[Fresco 的参考实现](https://github.com/LOG-postech/fresco/blob/5733002/references.py#L234-L238) 先拿到实际增量，再做欧氏投影。

若只想替换最后的投影，可以冻结本步状态，取实际增量 $d_0$，直接计算

$$
d_H=d_0-d_0Q(Q^\top BQ)^{-1}Q^\top B.
$$

这里 $B$ 是选定的正定逆度量。该式对任何 $d_0$ 都满足约束。只有 $d_0=-gH^{-1}$ 时，才对应第 3 节以当前梯度 $g$ 为线性项的二次模型。动量、解耦权重衰减、状态更新都会改变这个解释。把梯度投影后重新跑 NAdamW 还会改变未来的动量轨迹，不能用上述固定矩阵算式替代。

另一个现实问题是成本。Adam 的每行二阶矩通常不同，因此每行的 $Q^\top BQ$ 也可能不同。即使 $B$ 是对角阵，各行也不一定能共享一次分解。下一步应先测量欧氏投影后出现上升方向的频率，再决定是否值得引入逐行求解或低秩近似。

## 9. 验证

运行 [数值检查脚本](experiments/check_preconditioning.py) 可用随机正定矩阵交叉验证两种求解方式、补偿的可行性及与第 04 篇的等价关系。第 6 节的迭代测试逐轮核对残差递推、约束和目标下降量，并将最终结果与第 3 节的直接解比较。这些检查只验证线性代数结论。
