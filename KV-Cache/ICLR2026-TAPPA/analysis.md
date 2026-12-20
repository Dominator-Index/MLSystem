# TAPPA：注意力模式的可预测性从哪里来

依据[ICLR 2026 正式论文](paper.pdf)，主要阅读正文和附录中的证明、预算规则与消融。本笔记将论文结论与需要附带的条件分开说明。

## 1. 问题与动机

注意力图中同时存在竖线、斜线、周期条纹和跳跃式检索。只根据图形给 head 命名，仍然无法回答：为什么有些 head 可以用历史预测，有些 head 很难预测？应当对哪些层分配更多缓存？

TAPPA 从自回归解码的时间连续性切入：已有历史 Keys 固定，新的 Query 决定当前会访问哪里。Query 的变化与位置编码共同塑造注意力模式，而非仅靠“位置近”或“过去被关注过”。

## 2. 与 AttentionPredictor 的区别

[AttentionPredictor](../NeurIPS2025-AttentionPredictor/analysis.md) 训练 CNN 预测下一步注意力，并选择预取的 KV。TAPPA 的主要贡献是解释模式及其条件，再将 **q-similarity** 用作预算分配和剪枝的代理指标。

因此 TAPPA 不是把前一篇的 CNN 换成另一个网络，也没有直接预测未来每个 token 的分数。

## 3. 统一的数学表示

按论文记号，用相对旋转 $R_{t-i}$ 写未归一化注意力：

$$
a_{t,i}=q_t^\top R_{t-i}k_i,\qquad A_t=\operatorname{softmax}(a_t).
$$

$q_t$ 是步 $t$ 的 Query，$k_i$ 是历史 Key，旋转表示 RoPE。论文为分析省略缩放因子。两步之间有

$$
a_{t+1,i}-a_{t,i}
=(q_{t+1}-q_t)^\top R_{t+1-i}k_i
+q_t^\top(R_{t+1-i}-R_{t-i})k_i.
$$

这将变化拆成 Query 漂移和 RoPE 相位漂移。即使未旋转 Query 完全相同，后一项也可能变化；因此“Query 相似”与“实际概率完全相同”不能画等号。

论文不同位置的相对旋转正负号、相位记号存在表述差异。实现时必须统一 Q/K 的旋转方向和维度配对。旋转恒等式的一致约定很重要，但不影响这里“内容变化 + 相位变化”的分解思想。

## 4. 哪些模式可以由连续性解释

![理论与下游应用概览](figures/overview.png)

图来自官方仓库 `assets/intro.png`。

### 4.1 Re-access：为什么重复关注同一位置

Theorem 5.1 假设相邻 Query 变化小，历史 Keys 固定，而且一个低频 RoPE 通道占主导。在这些条件下，固定位置的 logit 随时间变化较小，原来高分的位置倾向继续保持高分。

“低频”减少一步移动引入的相位扰动，“Query 连续”减少内容扰动。若想保证某个位置一直是 Top-K，还需要它与竞争位置有足够分数间隔；单纯所有 logit 小幅变化不保证边界排名不交换。

### 4.2 Sequential：为什么会出现斜线

Theorem 5.2 假设

$$
\lVert q_{t+1}-q_t\rVert\le\epsilon,\qquad
\lVert k_{i+1}-k_i\rVert\le\epsilon.
$$

同时将 Query 和 Key 的位置向前移动一步，二者的相对位置不变，因而 RoPE 相对旋转保持不变。在向量范数受控时得到

$$
|a_{t+1,i+1}-a_{t,i}|\le C\epsilon.
$$

这解释沿 $(+1,+1)$ 方向的近似平移不变性：某个相对偏移的高分能向斜线方向延续。它是带条件的稳定性解释，不表示高相似度本身必然产生清晰、稀疏的高亮斜线。

### 4.3 周期斜线与 Seasonal

若某个 RoPE 通道 $m^*$ 主导，频率为 $\theta_{m^*}$，相位重复对应的连续周期为

$$
T=\frac{2\pi}{\theta_{m^*}}.
$$

实际 token 位置是整数，而且其他通道仍有贡献，所以图上的间距应理解为近似周期，不必恰好等于整数 $T$。

Theorem 5.4 再考虑 Q/K 的周期性：$q_{t+L}\approx q_t$、$k_{i+L}\approx k_i$，并要求 $L$ 与主导 RoPE 周期兼容。相应 attention 模式可周期重现。这里是长间隔规律，不要求每个相邻步都高度相似。

## 5. “低相似度导致不可预测”应怎样理解

Proposition 4.1 分析 Query 漂移大时 logit 变化的下界。附录 A 不只使用“大漂移”这一条件，还要求漂移方向对至少一个旋转后 Key 有足够投影、Key 范数有下界，得到

$$
\lVert a_{t+1}-a_t\rVert_\infty
\ge \alpha B_{k,\min}\lVert q_{t+1}-q_t\rVert
-2\lVert q_t\rVert B_K.
$$

这里 $B_K$ 是 Key 范数上界，$\alpha$ 控制非退化投影。只有右侧为有意义的正值时，它才给出非平凡变化下界。仅说“不是严格正交”不足以在所有轨迹上获得统一、足够大的下界常数。

以下是阅读时需要保留的限定：

- Query 变化若大部分落在历史 Keys 看不到的方向，范数很大也可能不改变历史打分。
- 大幅 logit 变化不等于统计意义上的“无法预测”。规律交替、周期运动也能有很大的相邻差异。
- softmax 保持当前向量内部的排序，但不会原样保持幅度。所有 logit 加相同常数，概率完全不变。
- 余弦相似度高只限制方向，不自动限制 Query 范数变化；将其等价成欧氏小扰动还需要范数条件。

所以 q-similarity 更适合被理解为**有经验支持的可预测性代理信号**，而非对所有 attention 序列的充要判据。作者对 Seasonal 的讨论本身也表明：相邻连续性之外还存在长间隔规律。

## 6. 用于 KV Cache：难预测的层分到更多预算

附录 G.1 基于 CAKE 的层偏好分数 $P_l$，加入 q-similarity：

$$
P_l'=P_l+\alpha(1-S_l),\qquad
S_l=\operatorname{sim}(Q_l[-S_w:]).
$$

$S_w$ 是计算相似度的近期窗口，$S_l$ 为该层 Query 相似度，$\alpha$ 控制新增项权重。近期变化越大，$1-S_l$ 越高，分配越保守。

总预算 $B_{\mathrm{total}}$ 按归一化分数分配：

$$
B_l=\frac{P_l'}{\sum_jP_j'}B_{\mathrm{total}}.
$$

这解决的是**各层分多少 KV**，不是直接决定该层保存哪些具体 token。层内选择仍要配合原有压缩机制，整数预算、上下限和近期窗口也要在实现中处理。

$\alpha=0$ 回到原来的 CAKE 分数；论文还评估只依赖 q-similarity 的极限设置。公开运行示例采用 `alpha="inf"`、预算 1024、窗口 32；不能把这个示例当作所有模型的统一最优超参数。

## 7. 用于剪枝：和 Block Influence 联合，而非单独凭相似度删层

附录 G.2 对 ShortGPT 的 Block Influence 作调整：

$$
\mathrm{BI}'_l=\mathrm{BI}_l+\beta(1-q_l).
$$

$q_l$ 是层的 q-similarity；低相似度使重要性分数上升，因而更可能被保留。按分数升序删除低分层。官方实现说明还对 BI 与相似度做归一化，实际复现应以 `Prune/` 的完整流程为准。

校准阶段使用 PG19 收集 hidden states 和 Query，再计算分数及剪枝顺序。这是离线代理排序，不是推理每个 token 都重新裁剪模型。Query 连续并不严格等价于层没有价值，方法的实用性主要靠下游结果验证。

## 8. 实验和证据

模式分析主要使用 Llama3.1-8B、Qwen2.5-7B，在 GSM8K、AIGC 上检查层/头分布，并做主导通道、RoPE 与 Q/K 连续性相关分析。附录指出同层 heads 的相似度往往更接近、层间差异更明显，这是使用层级预算信号的一个经验依据。

KV 实验在 LongBench 上对比 StreamingLLM、H2O、SnapKV、PyramidKV、CAKE；附录还与 Expected Attention、DuoAttention 的相应配置比较。不同机制要按相同预算和改造方式解释，不能把层级预算改造等同于完整替代原方法。

Table 2 的结构剪枝平均分举例：

| 模型与剪枝比例 | ShortGPT | 加入 TAPPA |
|---|---:|---:|
| Llama2-7B，31% | 54.48 | 55.82 |
| Llama3.1-8B，28% | 53.51 | 59.11 |
| Llama3.1-8B，31% | 50.96 | 54.21 |
| Qwen2.5-7B，43% | 46.04 | 48.60 |

这些是指定常识评测集合的平均分，不是生成速度提升比例；平均提升也不保证每个子任务提升。附录 H 比较相似度定义及 $\alpha,\beta$ 的敏感性，说明指标和权重都需要明确校准。

## 9. 它对我们的时序预测想法意味着什么

AttentionPredictor 已覆盖可独立训练的时间序列预测外挂；TAPPA 又明确指出不同层/头具有不同程度的时间规律。因此，在设计 GRU 或 SSM 时，至少需要分层检查预测误差、稀疏历史偏差和失效时的保守动作。

比较自然的待验证问题是：当近期规律不足以预测突发访问时，系统是否知道自己不确定，以及应额外保留多少信息。但 q-similarity 是否能可靠衡量这种不确定性、能否带来端到端收益，仍需实验，不能从这篇论文直接推出。

我们之前 Region 4 的回暖图，只观察了一个聚合区域的份额变化，不能据此给该区域或整个模型判定“高/低 q-similarity”。两者的统计对象不同。

## 10. 代码入口和复现边界

官方代码在 `/usr/data/LLM-TAPPA`，通过 [LLM-TAPPA](LLM-TAPPA) 软链接访问。

| 目录或文件 | 用途 |
|---|---|
| `KVCache/pred_kvcache.py` | LongBench 预测与评测入口 |
| `KVCache/tappa/tappa_qsim.py` | Query 相似度工具 |
| `KVCache/tappa/model/` | Llama / Qwen2 接入 |
| `Prune/compute_q_similarity.py` | 离线相似度计算 |
| `Prune/build_prune_order.py` | 合成分数与剪枝顺序 |
| `Prune/eval_lm.py` | 剪枝评测 |

`Visualization/` 在官方 roadmap 中仍是 TODO。此次完成论文、海报、代码归档和阅读，尚未安装特定版本依赖或验证运行；不能将 Qwen2 接入直接当作 Qwen3 已适配。

## 11. 完整故事线

TAPPA 从 Query 随时间怎样变化出发，结合 Key 几何和 RoPE 解释局部稳定模式，再把这个解释压缩成 q-similarity 信号，用于分配缓存预算和辅助剪枝。其价值是把注意力图的观察与具体系统决策联系起来；适用边界是这些几何条件与经验相关性都不等于普遍的可预测性保证。
