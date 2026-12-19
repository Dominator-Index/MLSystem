# DynamicKV Figure 1 · AIME24 注意力轨迹

这项实验复现 Figure 1 的**注意力观测方式**：使用 Qwen3-8B 生成数学推理轨迹，查看每个历史区域得到的注意力怎样随生成进度变化。它不是 DynamicKV 压缩算法的精度评测，也不需要训练 GRU。

## 1. 论文中能确认的设置

[论文](../../paper.pdf) §3、Figure 1 与 §5.1 给出：

- 模型：Qwen3-8B。
- 区域：与 KV 块对齐，每个区域至多 128 tokens。
- 数学质量实验：batch size 1，最多 **32,768 个输出 tokens**。
- Figure 1 的 AIME24 横轴是 decoded tokens，轨迹延伸到约 32K。

这里的 32K 是**生成预算**，不是 32K 输入。总上下文还包括题目和聊天模板。自然遇到 EOS 就停止，不追加无意义文本，也不屏蔽 EOS 来凑满长度。

论文没有公布 Figure 1 的具体题号、完整 token 轨迹、采样种子及完整绘图聚合配置。因此不能保证逐像素复现原图。下述选择全部明确记录，不能当作作者未公开的参数。

## 2. 本次设置

在查看生成结果前固定两道无须额外图像输入的题：**AIME24 I 第 15 题、II 第 14 题**。两次使用相同 seed 42，各自独立生成。

| 设置 | 值 |
|---|---|
| 模型 | 本地 Qwen3-8B，revision `b968826d9c46dd6066d109eabc6255188de91218` |
| 参数 / KV 精度 | BF16，无 KV 压缩 |
| 生成方式 | Qwen3 thinking 模板；temperature 0.6、top-p 0.95、top-k 20 |
| 最大输出长度 | 32,768 tokens |
| 区域大小 | 128；prompt 结束时关闭其最后一个区域，回答另起区域 |
| 统计窗口 | 连续 128 个生成 tokens，最后不足 128 的窗口单独保留 |
| 层 / 头 | 全部 36 层、每层全部 32 个 query heads |
| 设备 | GPU 2 / 3 各跑一条轨迹，batch size 1 |

采样设置来自本地官方模型的 generation config，不声称是原论文的采样设置。题目文本来自已经归档的 PM-KVQ AIME24 数据。

## 3. 怎样计算每个格子的颜色

先用 SDPA 生成并保存完整 token 序列。然后 teacher-force 回放**同一条序列**，逐层提取 eager attention，立刻按区域归约，不保存完整的逐层注意力矩阵。

对窗口 $I_t$ 和区域 $p$，绘制：

$$
S_{p,t}=\frac{100}{LH\lvert I_t\rvert}
\sum_{\ell=1}^{L}\sum_{h=1}^{H}\sum_{q\in I_t}\sum_{k\in p}
\alpha_{\ell h q k}.
$$

即先对区域内 key tokens 求和，再对 query tokens、层、头求平均，转换为百分比。论文 Eq. (2) 对层与头求和；这里除以 $LH$，对应 Figure 1 的 **share (%)** 表示。所有区域的份额合计约为 100%。

- 横轴：已生成 tokens 数；输入 prompt 不计入横轴。
- 纵轴：区域编号，包含 prompt 与已生成回答。
- 颜色：窗口内平均注意力份额，对数色标。
- 灰色：尚未创建的区域；低于 0.01% 的颜色饱和在色标下界。
- 下方曲线：预先固定的区域 0、4、16、32，不根据图中峰值挑选。

统计 query 是回放中的生成 token 位置，包括自身因果位置；第一枚生成 token 对应的观测是它作为 query 时的注意力，而不是生成它的最后一个 prompt query。窗口内刚创建的区域也计入统计，创建前的注意力为零；研究“旧区域回暖”时应看远离对角线的部分。

SDPA 与 eager 存在浮点计算差异，因此这是固定轨迹上的注意力测量，不保证与生成内核的每个中间浮点值逐位一致。没有修改权重或量化缓存。

## 4. 运行

```bash
source /usr/data/kv-cache-resources/activate.sh qwen3
CUDA_VISIBLE_DEVICES=2 python run.py \
  --problem aime_2024_I/15 --seed 42 --max-new-tokens 32768 \
  --output /usr/data/kv-cache-resources/experiments/dynamickv-figure1/aime24-I-15
```

第二条改为 `--problem aime_2024_II/14`，并使用另一个输出目录。已保存 `tokens.npz` 时，可以加 `--replay-only` 只重做注意力统计和绘图。

每条运行保存：

- `prompt.txt`、`response.txt`：实际模型输入及回答。
- `tokens.npz`：完整 token IDs 和 prompt 长度。
- `generated.partial.npy`：生成中每 128 tokens 保存的进度。
- `attention.npz`：区域份额矩阵、窗口结束位置和已创建区域数。
- `attention.png`、`attention.pdf`：热力图及固定区域曲线。
- `settings.md`、`run.log`：参数和运行状态。

本机运行目录：`/usr/data/kv-cache-resources/experiments/dynamickv-figure1/`。代码目录中的 [results](results) 是指向该目录的软链接，可以直接查看两条实验的图和日志。

- [AIME24 I-15 图](results/aime24-I-15/attention.png) · [PDF](results/aime24-I-15/attention.pdf)
- 第二条实验目录：[AIME24 II-14](results/aime24-II-14)

## 5. 验证与状态

- 16-token 整模型生成、回放和绘图测试通过。
- `test_recorder.py` 在小型 Qwen3 上把归约结果与完整 attention tensors 直接比较，结果一致。
- 插入记录器前后 eager logits 一致；小模型 SDPA / eager logits 在容差内一致。
- 回放时每个窗口检查全部层均被统计，份额合计与 100% 的误差不超过 0.05 个百分点。

两条正式轨迹已启动。完成后归档真实图像与统计，不用示意数据代替实验结果。

## 6. Region 4 局部图

只显示第一条轨迹的 **6K–10K decoded tokens**，纵轴为实际百分比，未平滑或重新归一化；每个点仍是原始 128-token 窗口的统计值。这是事后选择的展示窗口，不用于估计回暖事件的发生频率。

![Region 4 local attention share](figures/region-4-6000-10000.png)

[PDF](figures/region-4-6000-10000.pdf) · [原始点数据](figures/region-4-6000-10000.csv)。同名文件也放在 `results/aime24-I-15/`，方便从实验结果目录打开。

复绘：在本目录激活 `qwen3` 环境后执行 `python plot_region.py`。可用 `--region`、`--start`、`--end` 改变区域和局部范围。
