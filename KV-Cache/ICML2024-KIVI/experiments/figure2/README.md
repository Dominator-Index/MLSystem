# 01 · KIVI Figure 2 最小复现

已完成一次真实 Llama-2-13B 前向，复现 Figure 2 中 Llama 部分的分布现象：**K 的少数通道在多个 token 上持续较大；V 没有同样显著的固定通道大值。**

## 图与数据

- [3D 图 PNG](results/figure2_minimal_post_rope.png) · [PDF](results/figure2_minimal_post_rope.pdf)
- [热力图 PNG](results/figure2_heatmap_post_rope.png) · [PDF](results/figure2_heatmap_post_rope.pdf)
- [原始 K/V 数值 NPZ](results/kv_head0.npz) · [统计 CSV](results/statistics.csv)
- [输入文本](results/input.txt) · [token IDs](results/input_ids.npy) · [运行记录](results/run.md)
- [最小复现代码](reproduce.py)

![KIVI Figure 2 最小复现](results/figure2_minimal_post_rope.png)

![热力图：横轴 token、纵轴 channel](results/figure2_heatmap_post_rope.png)

## 设置

- 模型：`meta-llama/Llama-2-13b-hf`，使用已有完整本地模型，无需重新下载。
- 模型 revision：`5c31dfb671ce7cfe2d7bb7c04375e44c55e815b1`。
- 输入：CoQA validation 第 0 条的 story，前 256 tokens（含 BOS）；未根据出图效果筛样本。
- 层编号：16、31；head 编号：0。均为 **0-based**。
- Llama-2-13B 是 MHA：这里 head 0 是第一个 attention head 对应的 K/V，通道维数 128。
- 从原生 `past_key_values` 提取，K 已经过 RoPE；实际 FP16 缓存转换为 FP32 后仅用于保存/绘图。
- 在物理 GPU 7（A100 80GB）运行一次前向；没有生成 token、量化或训练。PyTorch 峰值分配约 24.61 GiB。

原论文 Figure 2 同时包含 Falcon-7B，本次只做 Llama-2-13B 部分。官方 `vis/vis.ipynb` 提供取绝对值画 surface 的方法，但其输入 `sample` 未给出，因此这里复现的是现象与指定层/head，不声称恢复原图的精确输入和数值。

## 怎样读图

3D 图的横轴是 token、另一水平轴是 head 内的 channel，高度为缓存绝对值。热力图中，横贯很多 token 的亮线表示同一个 channel 持续偏大。

图没有按行/列归一化。各面板使用各自的绝对数值范围，须结合坐标与色条比较，不能只比较颜色。

令每个通道在 256 tokens 上的平均绝对值为 $a_c$，以 $\max_c a_c / \operatorname{median}_c a_c$ 描述通道间的差异：

| 层 | 缓存 | 最大绝对值 | 最大通道均值 / 通道均值中位数 |
|---|---|---:|---:|
| 16 | K | 15.086 | 17.20 |
| 16 | V | 5.590 | 1.90 |
| 31 | K | 15.930 | 20.60 |
| 31 | V | 2.348 | 1.60 |

这说明该样本中 K 的固定通道幅值差异明显更大，不代表 V 完全没有离群值。单样本、两层、一个 head 的结果也不能替代全模型统计。

这个现象解释了为什么 K 按通道量化能够避免大值通道挤占其他通道的量化范围。**Figure 2 本身不能证明 V 按 token 量化一定更好**；原论文也指出，解释 V 的选择还需要注意力输出误差分析（Table 2），而不只是看分布图。

## 重跑

在仓库根目录：

```bash
CUDA_VISIBLE_DEVICES=7 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 \
  /usr/data/KIVI/.venv/bin/python \
  MLSystem/KV-Cache/ICML2024-KIVI/experiments/figure2/reproduce.py
```

只用保存的原始数值重新绘图，不需要加载模型或 GPU：

```bash
/usr/data/KIVI/.venv/bin/python \
  MLSystem/KV-Cache/ICML2024-KIVI/experiments/figure2/reproduce.py --plot-only
```

官方可视化参考：`/usr/data/KIVI/vis/vis.ipynb`，源码 commit `876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6`。

运行日期：2026-12-20。[返回 KIVI](../../README.md)。

## Pre-RoPE / Post-RoPE 对照

同一个模型、输入、层和 head，再执行一次前向，通过 `k_proj` / `v_proj` 的 forward hook 直接取投影结果，得到旋转前的 K/V；旋转后的 K 取自实际缓存。不是对已有图像修改，也不是估计逆旋转。

- [Pre-RoPE 3D PNG](results/figure2_minimal_pre_rope.png) · [PDF](results/figure2_minimal_pre_rope.pdf)
- [Pre-RoPE 热力图 PNG](results/figure2_heatmap_pre_rope.png) · [PDF](results/figure2_heatmap_pre_rope.pdf)
- [Pre-RoPE 原始数据](results/kv_head0_pre_rope.npz) · [Pre/Post 核对](results/rope_checks.md)

原来的 3D 与热力图均已加 `_post_rope` 后缀。每个 layer/K/V 的 pre、post 面板使用相同色条范围及 3D 高度范围，方便直接比较；不同 layer/K/V 仍分别定范围。

RoPE 只旋转 Q/K，不作用于 V。因此两套图中的 V 应完全相同。检查还验证 K 的逐 token 向量范数在 FP16 误差范围内保持不变。

![Pre-RoPE 热力图](results/figure2_heatmap_pre_rope.png)
