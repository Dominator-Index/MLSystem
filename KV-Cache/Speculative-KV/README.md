# Speculative KV：低比特常驻与按需恢复

研究草案 · 2026-12-08。本文记录可行性判断、初步推导和实验设计，尚未实现系统或测得性能。

## 01 可行性判断

**这个方向可以实现，建议将第一版定义为“GPU 低比特 KV 常驻 + 当前 Query 的风险检查 + 按需加载残差 + 提交当前层输出前修复”。** 能否成为有价值的系统方法，取决于触发是否可靠、修复是否足够局部，以及节省的显存和访存能否抵消检查、传输与补算成本。

Attention share 突然升高，表示当前 Query 对某段历史分配了更多权重。它可以提供恢复线索，但需要结合量化误差判断：高占比区域也可能已经被低比特表示得很好，低精度 K 则可能把原本重要的区域算成低占比。

建议先用 **CPU 内存保存高精度副本或残差**，验证逐层恢复。NVMe 可以作为后续冷数据层。把当前层恢复的延迟交给下一层掩盖，需要显式处理依赖和回滚。

**优先阅读补充：[SpeCache · ICML 2025](../ICML2025-SpeCache/README.md)**。它已研究低精度常驻、主机高精度 KV 与投机预取，应纳入核心对照。当前步检查与局部修复的额外价值，需要在这个已有框架上验证。

## 02 与 DynamicKV 的关系

[DynamicKV 原文](https://openreview.net/pdf?id=ReOTai8HD3)的 §4.1–4.6 将历史上下文组织为区域，在决策边界预测下一时间区间的需求与降精度风险，再选择需要加载残差的区域。区间内保持已选精度配置。原文与归档说明见[本地阅读入口](../ICLR2027-UnderReview-DynamicKV/README.md)。

| 维度 | DynamicKV | 本文拟研究的方案 |
|---|---|---|
| 决策时机 | 区间边界，面向下一区间 | 当前层、当前 Query，输出提交之前 |
| 主要信号 | 预测的注意力需求与降精度风险 | 当前注意力估计、量化误差和不确定性 |
| 恢复数据 | GPU 低比特基础表示与主机残差 | 可沿用基础表示与残差，也可先用主机高精度副本 |
| 主要代价 | 预测器、预算分配和边界迁移 | 检查、即时迁移、局部补算，必要时回滚 |
| 可结合的方式 | 预测用于提前准备数据 | 运行时检查覆盖预测遗漏 |

DynamicKV 本身已经有主机残差恢复。其式 (6) 用低比特基础表示加量化残差恢复近似高比特状态。若研究目标是恢复到 BF16/FP16 参考，需要保留足以重建该参考的副本或无损侧信息，并验证重建误差。恢复精度的质量取决于实际保留的信息。

更值得验证的研究问题是：**能否以低开销发现“当前确实需要更高精度”的区域，并在局部修复后取得更好的质量、显存与延迟折中？**

## 03 一次解码步怎样执行

第一版以单层为提交边界，Query 保持常规计算精度。

```mermaid
flowchart TD
    A[当前层输入与 Query] --> B[低比特 KV 计算与区域统计]
    B --> C{运行时检查是否触发恢复}
    C -->|否| G[提交当前层 Attention 输出]
    C -->|是| D[从 CPU 异步加载所需块的残差或高精度 KV]
    D --> E[重算受影响块的 Attention 摘要]
    E --> F[全局归一化合并与再次检查]
    F -->|通过| G
    F -->|仍超出误差预算| H[扩大恢复范围或整头回退]
    H --> F
    G --> I[输出投影与本层后续计算]
    I --> J[下一层]
```

检查器应同时有精度容差、恢复范围和资源上限。若使用严格误差保证，终止路径需要能执行选定的高精度参考，并计入其 staging 内存。启发式触发器的效果通过实验衡量。

“暂停”可以实现为多个 kernel 之间的调度边界：先统计和检查，再迁移、补算、提交。对已有融合 Attention kernel 做这种拆分或改造，本身就可能增加开销。

## 04 为什么只看 Attention share 突增还不够

以下公式先固定一层、一个头和一个 Query，只考虑因果掩码允许访问的位置。参考 KV 记为 $K,V$，低比特重建为 $\widetilde K,\widetilde V$。

$$
\widetilde z_j=\frac{q^\top\widetilde k_j}{\sqrt d},\qquad
\widetilde\alpha_j=\operatorname{softmax}(\widetilde z)_j,\qquad
\widetilde S_R=\sum_{j\in R}\widetilde\alpha_j.
$$

这里 $\widetilde S_R$ 是用低精度 K 得到的区域占比。参考占比 $S_R$ 使用参考 K。Key 量化可能改变排名，使 $S_R$ 很高而 $\widetilde S_R$ 很低。仅当 $\widetilde S_R$ 超过阈值才恢复，会漏掉这种情况。

此外，需要同时关注以下几种情况。

- 占比高但 KV 重建误差很小，恢复收益有限。
- 占比长期较高却没有突然上升，单纯检查变化量会忽略它。
- 某个头高度依赖一个区域，跨层、跨头平均后信号被稀释。
- 区域更长或包含 attention sink，较大总占比未必对应更大任务损失。

因此，可以把“占比 + 变化趋势 + 误差界或校准误差估计”作为候选信号，并按层、头检查，在共享 KV 的 GQA 组内合并加载请求。

### 04.1 一个可检验的保守触发思路

下面是标准范数不等式和 Softmax 单调性带来的推导，用于设计原型，不作为新颖性主张。

若在写入缓存时保存可靠的重建误差上界 $\epsilon_{K,R}$，满足区域中所有 token 的 $\|k_j-\widetilde k_j\|_2\le\epsilon_{K,R}$，那么

$$
|z_j-\widetilde z_j|\le\frac{\|q\|_2\epsilon_{K,R}}{\sqrt d}=e_R.
$$

在每个区域都具备这样的误差界时，令 $e_j$ 为 token 所属区域的界，可以构造参考区域占比的保守上界

$$
S_R\le U_R=
\frac{\sum_{j\in R}\exp(\widetilde z_j+e_j)}
{\sum_{j\in R}\exp(\widetilde z_j+e_j)+\sum_{j\notin R}\exp(\widetilde z_j-e_j)}.
$$

计算时使用稳定的 log-sum-exp 或分块摘要。掩码位置不参加求和。界需要覆盖实际量化、缩放、裁剪和所采用的 RoPE 表示，额外算术误差也要纳入严格保证。

$U_R$ 可以防范“低精度占比很低，但真实占比仍可能很高”的情况。代价是界可能过松，导致大量恢复。它只约束注意力质量，完整的输出误差检查还需要 value 的误差与分布变化项。

## 05 恢复 V 与恢复 K 的补算不同

### 05.1 只恢复 V，固定注意力权重

若 K 和权重 $\alpha_j$ 保持不变，只将区域 R 的 value 改为 $v_j+\Delta v_j$，则

$$
\Delta o_R=\sum_{j\in R}\alpha_j\Delta v_j,\qquad
\|\Delta o_R\|\le S_R\max_{j\in R}\|\Delta v_j\|.
$$

这解释了为何“占比 × value 重建误差”比单纯占比更贴近输出风险。这个结论以固定权重为前提。

### 05.2 恢复 K，需要更新全局归一化

恢复 K 会改变该区域的 logit，也会改变所有区域共享的 Softmax 分母。补算必须把这种影响传递到最终输出。

可以为每个存储块 B 保存稳定的 Attention 摘要

$$
m_B=\max_{j\in B}z_j,\qquad
l_B=\sum_{j\in B}e^{z_j-m_B},\qquad
u_B=\sum_{j\in B}e^{z_j-m_B}v_j.
$$

这里 B 仅包含可见位置，完全被掩码遮挡的块不参加合并。对升级块重新计算摘要，其他块复用原摘要，然后合并

$$
m=\max_B m_B,\qquad
o=\frac{\sum_B e^{m_B-m}u_B}{\sum_B e^{m_B-m}l_B}.
$$

这是分块 Softmax 的代数重组。给定固定 Query、掩码与每块选定的 KV 表示，它得到对应混合精度 Attention 的结果，实际实现还存在浮点舍入误差。应与同一混合精度布局的稠密参考计算比较，再单独衡量其相对完整高精度参考的误差。基础计算方式可参考 [FlashAttention](../Tutorial/Papers/02-Systems/P04-NeurIPS2022-FlashAttention/README.md)。

逐块保存 $u_B$ 会产生与 head dimension 相关的临时空间和读写成本，原型需要将它计入峰值显存与延迟。融合 kernel 通常不显式保存全部 token 权重，区域统计与修复摘要需要专门设计。

## 06 “用下一层掩盖传输”需要满足什么条件

下一层的 Query 依赖当前层的输出。当前层恢复后输出发生变化，基于旧输出计算的下一层 Query 和新写入 KV 都可能失效。

有两种清楚的实现路径。

1. **层内修复后提交**。当前层检查通过后再进入下一层。实现更直接，可以尝试用其他请求、可独立计算的头或块掩盖部分传输。
2. **投机执行与回滚**。下一层先用暂定输出计算，保存检查点并标记暂定 KV。若上游修复，丢弃受影响结果并重放依赖计算。需要把检查点、重算和流水线气泡都计入成本。

另一种有用的方式是在较早层提前估计较晚层会使用哪些 KV，然后预取。这正是 [InfiniGen](https://www.usenix.org/conference/osdi24/presentation/lee) 的相关思路：利用当前层信息和下一层的部分计算预测需要的数据，提前从主机取回。

完整、归一化的当前步 share 通常要等可见 keys 的归约完成后才能确定。为了更早启动传输，可以使用部分统计或界，但需要另外验证触发可靠性。

## 07 CPU、NVMe 与成本模型

第一版建议采用 pinned CPU DRAM、独立传输 stream 和事件同步，并检查硬件是否支持计算与复制重叠。这些是实现异步 H2D 的基础条件。实际能掩盖多少时间，仍由计算依赖和资源竞争决定。[CUDA 官方指南](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#asynchronous-and-overlapping-transfers-with-computation)

NVMe 更适合作为容量层。若直接在当前层等待 SSD 冷数据，I/O 请求延迟、排队和传输会进入关键路径。可以先做“NVMe → CPU 预取 → GPU 按需恢复”的分级方案，再与纯 CPU 方案实测比较。

恢复一个区域、一个模型层，若加载全部 $H_{KV}$ 个 KV 头，区域长度为 $n_R$、头维度为 $d$，K/V 残差分别为 $b_R^K,b_R^V$ bit，则载荷近似为

$$
B_{\mathrm{fetch}}=n_R H_{KV}d\frac{b_R^K+b_R^V}{8}.
$$

还要加入缩放参数、索引、对齐和打包开销。单头触发时，迁移粒度可能扩大到整个 GQA 组或物理块。只恢复当前层所需块可以减少过度传输，一次加载所有层则需累计所有层的字节数。

对一次层计算，可先用下面的近似模型分析盈亏

$$
T_{\mathrm{candidate}}\approx T_{\mathrm{low}}+T_{\mathrm{guard}}
+\mathbb E\left[\mathbf1_{\mathrm{trigger}}
\left(\max(0,T_{\mathrm{fetch}}-T_{\mathrm{overlap}})+T_{\mathrm{repair}}\right)\right].
$$

$T_{\mathrm{overlap}}$ 只计真正能独立推进的计算。模型尚未表示排队、资源争用和跨层回滚，最终以端到端测量为准。逐 token 的开销需要累计所有层。

显存统计应覆盖低比特基础表示、量化元数据、已升级块、传输暂存、Attention 摘要与回滚检查点。CPU 副本和 NVMe 容量分别报告。吞吐改善可能来自更大的 batch，因此也要报告固定 batch 下的单请求延迟。

## 08 需要优先比较的已有工作

下表区分原论文事实与本方案的研究问题。这些工作中，只有前三篇属于本次整理的 DynamicKV 直接实验 baseline。

| 工作 | 与方案的关系 | 需要比较的问题 |
|---|---|---|
| [KIVI · ICML 2024](../ICML2024-KIVI/README.md) | 低比特缓存的基础对照 | 更好的静态量化是否已经足够 |
| [MiKV · arXiv 2024](../arXiv2024-MiKV/README.md) | 根据重要性分配精度 | 同显存预算下，运行时恢复是否有额外收益 |
| [PM-KVQ · ICLR 2026](../ICLR2026-PM-KVQ/README.md) | 随生成过程调整精度 | 历史区域重新被访问时的行为 |
| [SpeCache · ICML 2025](../ICML2025-SpeCache/README.md) | 低精度 GPU 副本、CPU 原始 KV 与下一步预取 | 当前步修复能否有效补救预取遗漏 |
| [DynamicKV · ICLR 2027 在审](../ICLR2027-UnderReview-DynamicKV/README.md) | 预测需求与风险，主机残差可逆恢复 | 即时检查能否覆盖预测遗漏，能否与预取结合 |
| [QEvict · arXiv 2026](../Tutorial/Papers/03-Quantization/P12-arXiv2026-QEvict/README.md) | 基于观测到的累计注意力调整缓存层级 | 各层级保留什么信息，迁移后实际恢复到什么精度 |
| [InfiniGen · OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/lee) | 跨层推测与主机 KV 预取 | 可重叠时间和预取误差 |
| [ShadowKV · 项目页面](https://bytedance-seed.github.io/ShadowKV/) | GPU 低秩 key、主机 value 与稀疏缓存重建 | 数据选择、迁移与吞吐如何共同优化 |
| [Runtime-Certified Bounded-Error Quantized Attention · arXiv 2026](https://arxiv.org/abs/2605.20868) | GPU INT8 K/INT4 V、CPU FP16 副本、逐头逐步误差检查与回退 | 与本方案高度接近，需要优先核对创新边界 |

最后一篇已有“压缩缓存 + 在线误差判断 + 高精度回退”的完整框架。作者在其 2048-block scratch 设置下报告，8K–128K 上下文的延迟为 dense 基线的 **2.7–4.8 倍**。这是该预印本的实验结果，提示检查与迁移成本值得研究，不能直接外推到其他实现。[原文 §9.9–11](https://arxiv.org/html/2605.20868v1)

潜在贡献可以落在更便宜且可靠的触发器、少量块的稳定补算、恢复缓存与预取协同，以及真实 Agent 任务上的系统收益。这些是待验证的方向，“低比特常驻、按需拉取高精度”这一总思路已经有接近的先例。

## 09 第一版实验计划

### 09.1 先验证是否存在值得恢复的事件

固定参考 token 轨迹，在相同的 Query 上比较低精度与高精度 Attention，记录每层、每头的区域占比和输出误差。重点统计“误差明显但低精度占比未突增”的事件比例。

同时建立离线 oracle：如果预先知道哪些块值得恢复，能减少多少误差、需要传输多少字节。Oracle 只用于估计上限，不参与可部署方法的决策。

### 09.2 做单层原型

先试 **K8/V4 常驻、CPU 保留高精度副本**，随后尝试 K4/V4 和残差编码。分别实现只修复 V、只修复 K、同时修复 K/V。K8/V4 是便于验证的起点，本身已有先例。

对同一 Query 和相同 KV 布局，验证局部补算与稠密参考结果的误差。覆盖 GQA、因果掩码、部分块、RoPE 和异常值。可以先将恢复数据放 GPU 测量补算上限，正式性能结果必须包含真实 CPU 传输。

### 09.3 接入端到端解码

| 对照 | 作用 |
|---|---|
| 完整 BF16/FP16 KV | 模型质量和显存参考，统一实际 dtype |
| 静态 K4/V4、K8/V4 | 检查动态恢复相对静态配置的收益 |
| KIVI、MiKV、PM-KVQ | 对齐 DynamicKV 的直接 baseline |
| DynamicKV | 比较预测式可逆分配，有实现条件时复现 |
| SpeCache | 核心对照，测量即时检查和修复相对提前预取的增益 |
| 仅 attention 突增触发 | 检验用户最初的机制 |
| 误差检查与局部恢复 | 检验可靠触发和修复的收益 |
| 预测预取 + 运行时恢复 | 检验两类策略能否互补 |
| 离线 oracle | 估计理想触发的上限 |

测试应包含突然回看早期约束、工具结果被再次引用和检索目标变化，搭配长上下文检索、数学推理与多步 Agent 任务。样例需要覆盖持续高占比、突然上升以及低精度漏报。

主要报告质量或任务成功率、logit/Attention 输出误差、对高误差事件的漏触发率、恢复字节数、恢复缓存命中率、反复升降精度次数、GPU 峰值与 CPU 内存，以及 P50/P95/P99 解码延迟和吞吐。各方法同时做同预算比较与质量—延迟—内存曲线。

### 09.4 怎样决定是否继续

先确定任务可接受的质量变化，再测量满足该约束时的显存与速度。如果可靠触发必须加载大部分 KV，或检查与传输耗时持续超过收益，就需要调整粒度、缓存策略或目标场景。仅测量理论 bit 数不能支持系统收益结论。

## 10 保证范围与命名

“Speculative KV”目前是这份草案的工作名。具体可描述为 **runtime-guarded KV refinement**，若实际向后续层推进并验证、回滚，再强调投机执行机制。

逐层 Attention 的局部误差约束，并不自动得到完整生成过程的等价性。历史 token、隐藏状态和 KV 可能已经受到之前近似计算影响。即使当前层完全恢复到该步保留的高精度 KV，也需要单独评估端到端质量。若要宣称与参考模型完全一致的输出或采样分布，需要额外的验证与重放机制。

## 11 参考资料

1. [DynamicKV: Predictive and Reversible KV-Cache Precision Allocation for Agentic LLM Inference](https://openreview.net/forum?id=ReOTai8HD3)，ICLR 2027 在审，重点阅读 §4–5。[本地归档](../ICLR2027-UnderReview-DynamicKV/README.md)
2. [DynamicKV baseline 索引](../README.md#02-dynamickv-的直接实验-baseline)，包含 KIVI、MiKV、PM-KVQ 的原文与配置说明。
3. Dean Calver. [Runtime-Certified Bounded-Error Quantized Attention: Per-Head, Per-Step Error Bounds for Compressed KV Caches with Dense FP16 Fallback](https://arxiv.org/abs/2605.20868)，arXiv:2605.20868v1，2026。
4. Wonbeom Lee et al. [InfiniGen: Efficient Generative Inference of Large Language Models with Dynamic KV Cache Management](https://www.usenix.org/conference/osdi24/presentation/lee)，OSDI 2024。
5. Hanshi Sun et al. [ShadowKV: KV Cache in Shadows for High-Throughput Long-Context LLM Inference](https://bytedance-seed.github.io/ShadowKV/)，项目页面与论文入口。
6. [QEvict: Recoverable Quantized KV Eviction for Attention-Drift-Robust Long-Context Decoding](https://arxiv.org/abs/2608.05326)，arXiv 2026。[本地归档](../Tutorial/Papers/03-Quantization/P12-arXiv2026-QEvict/README.md)
7. [CUDA C++ Best Practices Guide：Asynchronous and Overlapping Transfers with Computation](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#asynchronous-and-overlapping-transfers-with-computation)。
8. Shibo Jie et al. [SpeCache: Speculative Key-Value Caching for Efficient Generation of LLMs](https://proceedings.mlr.press/v267/jie25a.html)，ICML 2025。[本地归档](../ICML2025-SpeCache/README.md)

[返回 KV Cache 索引](../README.md)
