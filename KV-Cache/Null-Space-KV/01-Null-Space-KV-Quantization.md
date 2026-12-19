# 01 · KV Cache 量化中，Key 和 Value 的误差能否互相抵消？

[返回 KV Cache 索引](../README.md) · 研究笔记 · 2026-12-16

**可以在给定的 Query 上抵消。** Key 量化会改变各 token 的权重。只要调整 Value 后的加权和回到原值，Attention 输出就不变。零空间给出了保持这个加权和不变的所有自由方向。能否利用这些方向把 Value 放到低比特网格上，并且对未来 Query 仍有效，是需要实验回答的问题。

## 1. 从两个 token 看补偿为什么可行

设一个 Query 对两个 token 的原始权重为 $a$ 和 $1-a$，对应的 Value 向量是 $v_1,v_2$。Key 量化后，第一个 token 的权重增加了 $\delta$，第二个相应减少了 $\delta$。记 $b=a+\delta$。

如果 Value 不变，输出误差就是

$$
\widehat o-o=\delta(v_1-v_2).
$$

如果允许两个 Value 分别改变 $e_1,e_2$，输出恢复原值的条件是

$$
b e_1+(1-b)e_2=-\delta(v_1-v_2).
$$

记右端为 $r$。对任意向量 $z$，都可以取

$$
e_1=r+(1-b)z,\qquad e_2=r-bz.
$$

代回后，两项中与 $z$ 有关的部分恰好抵消。这里 **$r$ 补偿 Key 造成的偏差，$z$ 决定怎样在两个 token 之间分配误差**。量化时可以尝试选择 $z$，使两个调整后的 Value 都靠近可表示的数值。

换一个 Query，$b$ 和 $r$ 都可能改变。同一份缓存必须服务多个 Query，因此下面将多个约束一起写成矩阵。

## 2. 先定义需要保持的输出

考虑单个 Attention Head。$n$ 是缓存 token 数，$m$ 是用于构造约束的 Query 数。$Q,K$ 使用实际参与点积的坐标，包括模型采用的 RoPE 变换。

$$
Q\in\mathbb R^{m\times d},\quad K\in\mathbb R^{n\times d},\quad
V\in\mathbb R^{n\times d_v}.
$$

设 $M$ 是固定的 Attention Mask，Softmax 按行计算。带帽变量表示低比特存储后反量化得到的张量。

$$
A=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt d}+M\right),\qquad
O=AV.
$$

把 $K,V$ 换成 $\widehat K,\widehat V$ 得到 $\widehat A,\widehat O$。令 $E_K=\widehat K-K$、$E_V=\widehat V-V$，则有精确恒等式

$$
\boxed{\widehat O-O=(\widehat A-A)V+\widehat A E_V.}
$$

第一项来自权重变化，第二项来自 Value 变化。第二项使用 **量化 Key 后的权重**，因此公式已经包含两种误差的交互，无需对 Softmax 作一阶近似。

## 3. 分开量化时，各自有哪些自由度？

### 3.1 Key 的零空间在特征维度

若 $QE_K^\top=0$，所有可见位置的分数保持不变。对 $Q$ 做紧致 SVD，令 $Z_r$ 为非零奇异值对应的右奇异向量，定义

$$
P=Z_rZ_r^\top,\qquad P_\perp=I_d-P.
$$

由于 $QP_\perp=0$，对任意 $U\in\mathbb R^{n\times d}$，$K'=K+UP_\perp$ 都保持这组 Query 的点积分数。每个 Key 有 $d-\operatorname{rank}(Q)$ 个这样的自由度。

Softmax 还允许每行可见分数整体平移。若所有 Query 都能看到全部 Key，则保持权重不变的充要条件为

$$
QE_K^\top=c\mathbf 1_n^\top.
$$

有掩码时只需在各行未屏蔽的位置满足该条件。例如所有 Key 同时减去同一向量，对任意 Query 都成立。若只平移一个缓存块，其他块的分数没有相应变化，跨块权重通常会改变。

### 3.2 Value 的零空间在 token 维度

固定 $A$，保持输出的充要条件为

$$
AE_V=0.
$$

每个 Value 通道有 $n-\operatorname{rank}(A)$ 个自由度。单个 Query 只提供一个加权和约束，因此自由度是 $n-1$。随着 Query 增多，约束会变强。GQA 中共享同一份 KV 的各个 Query Head 也必须一起考虑，可沿行方向堆叠各自的 $Q$ 和 $A$。

## 4. 在量化前寻找更容易表示的 Key

设 $\mathcal B_K$ 是固定分组和位宽下允许的反量化张量集合。允许在 Key 的精确零空间中移动后再量化，可以写成

$$
\min_{B\in\mathcal B_K,\;U\in\mathbb R^{n\times d}}
\|K+UP_\perp-B\|_F^2.
$$

固定 $B$，将残差分解到两个正交子空间，就有

$$
\|K+UP_\perp-B\|_F^2
=\|(K-B)P\|_F^2+\|(K-B+U)P_\perp\|_F^2.
$$

选择 $U=B-K$ 即可使第二项为零。因此消去连续变量后得到

$$
\boxed{\min_{B\in\mathcal B_K}\|(K-B)P\|_F^2.}
$$

这说明可以直接搜索低比特码字，只惩罚 Query 可见的误差。这个目标把所有可见方向等权处理。若要最小化实际点积分数误差，应使用 $\|Q(K-B)^\top\|_F^2$，其中各方向按奇异值平方加权。两者通常具有不同的最优码字。

## 5. 联合量化时，如何让 Value 补偿 Key？

### 5.1 固定已量化的 Key，求出全部连续解

先按现有方法量化 Key，计算 $\widehat A$。定义需要补偿的输出残差

$$
R=(A-\widehat A)V.
$$

由第 2 节可知，精确补偿等价于 $\widehat A E_V=R$。记 $\widehat A^\dagger$ 为 Moore–Penrose 伪逆。精确解存在当且仅当

$$
(I_m-\widehat A\widehat A^\dagger)R=0.
$$

此时全部解为

$$
\boxed{
E_V=\underbrace{\widehat A^\dagger R}_{\text{最小范数特解}}
+\underbrace{(I_n-\widehat A^\dagger\widehat A)Z}_{\text{保持补偿结果的自由方向}}.
}
$$

若条件不满足，上式给出全部最小二乘解，剩余误差的最小范数为 $\|(I_m-\widehat A\widehat A^\dagger)R\|_F$。即使存在连续精确解，$V+E_V$ 也可能无法用给定的量化格式表示。

### 5.2 直接优化低比特码字

固定 Value 的 scale、zero point 和分组，求解

$$
\boxed{\min_{B\in\mathcal B_V}\|\widehat A B-AV\|_F^2.}
$$

可以先做一次普通舍入，再对码字进行局部调整。令当前残差为 $F=\widehat A B-AV$，$u_i=\widehat A_{:,i}$。将第 $i$ 个 token、第 $j$ 个通道的反量化值改动 $s$，则目标变化为

$$
\Delta L=2s\,u_i^\top F_{:,j}+s^2\|u_i\|_2^2.
$$

因此可以按以下步骤试验，无需显式构造 $n\times n$ 的零空间投影矩阵。

1. 从最近舍入的 $B$ 开始，计算当前 $F$。
2. 对当前码字尝试相邻的合法码字，分别计算 $\Delta L$。这里 $s$ 是反量化后的差值。
3. 只接受使目标下降最多且 $\Delta L<0$ 的候选，同时更新 $F_{:,j}\leftarrow F_{:,j}+s u_i$。
4. 一轮没有改进或达到搜索预算时停止，只存最终码字及原有量化元数据。

固定量化网格并顺序更新时，每次接受都会降低校准目标。并行修改同一通道的多个 token 会产生交叉项，需要重新计算联合代价。该算法不保证全局最优，也不保证未来 Query 的误差下降。

### 5.3 如果允许少量高精度 token

设 $S$ 是保留高精度的位置，$B$ 是当前完整缓存。只在 $S$ 上增加补偿 $C$，最小范数最小二乘解为

$$
C=\widehat A_{:,S}^\dagger(AV-\widehat A B).
$$

若选中的列无法覆盖残差，补偿只能消除其中一部分。即使列满秩，病态矩阵也可能放大补偿量。实验中应报告补偿范数，并将高精度值及索引计入总存储。

## 6. 未来 Query 未知，哪些结论还能保留？

历史 Query 的精确零空间可能对未来 Query 可见。设未来 Query 的未中心化二阶矩为 $H_Q=\mathbb E[qq^\top]$，谱分解为 $H_Q=U\Lambda U^\top$，则固定 Key 误差时

$$
\mathbb E\|E_Kq\|_2^2
=\sum_i\lambda_i\|E_Ku_i\|_2^2.
$$

小特征值方向可以作为近似零空间。它们在估计分布下对分数的平均影响较小，遇到新的检索目标仍可能产生大误差。若 $Q$ 已满列秩，截断小奇异值会引入误差，不能继续声称精确等价。

还要考虑缓存增长。未来新 token 会改变 Softmax 分母。若只优化一段旧前缀，需要在包含其他可见 token 的完整归一化下评价误差。只在块内做 Softmax 会遗漏该块与其他块之间的注意力质量变化。

## 7. 最小验证实验

**首个问题是联合舍入能否在相同存储预算下改善未来 Query 的输出。** 首轮固定同一份量化 Key，只改变 Value 的舍入策略，便于分离补偿本身的贡献。

| 对照组 | Value 的目标 | 要验证的问题 |
|---|---|---|
| 普通舍入 | $\|B-V\|_F^2$ | 标准量化基线 |
| 仅保护 Value | $\|\widehat A(B-V)\|_F^2$ | 忽略不可见误差是否有效 |
| K/V 联合补偿 | $\|\widehat A B-AV\|_F^2$ | 显式补偿 Key 误差是否带来额外收益 |
| 连续最小二乘 | 放宽第三组的低比特限制 | 估计离散码字带来的性能差距 |

- **数据切分**。用已观察的 Query 构造约束，按时间留出后续 Query 做测试。离线使用未来 Query 拟合的结果单独标为理想参考。
- **公平比较**。固定 K/V 位宽、分组、scale、zero point、保留窗口与搜索轮数。先测 INT4，再测 INT2。第二组和第三组使用相同的搜索实现。
- **效果指标**。分开报告校准段和未来段的相对输出误差、模型困惑度、长上下文检索准确率。按层和 Head 检查误差分布。
- **系统指标**。记录实际每 token 存储量、额外 Prefill 时间、峰值工作显存与 Decode 延迟。长序列按 Query 分块积累统计量，避免长期保存完整 Attention 矩阵。

如果第三组只在校准段领先，说明补偿依赖特定 Query。如果连续解很好而低比特结果差，应优先检查码字搜索和分组。若两组误差都很小却没有端到端收益，则需检查额外写入成本和下游任务对误差的敏感度。

## 8. 相关工作与待查重问题

- [KIVI](../ICML2024-KIVI/README.md) 提供 K/V 非对称量化基线。
- [Eigen Attention](https://arxiv.org/abs/2408.05646) 讨论在低秩空间中计算 Attention，适合对照子空间选择。
- [HeadQ](https://arxiv.org/abs/2605.03562) 已研究 Query 可见的分数误差、平移不变性及低秩残差修正。
- [KVLinC](https://arxiv.org/abs/2510.05373) 可用于比较旋转和线性修正方案。

本文待验证的具体假设是，固定低比特 Key 后，利用 Value 码字的选择吸收权重变化带来的输出偏差，能否在不额外存储残差的条件下改善未来 Query。以上推导和实验设计尚未建立方法的新颖性或实测收益。
