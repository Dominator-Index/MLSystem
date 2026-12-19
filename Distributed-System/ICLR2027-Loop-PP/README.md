# Loop-PP · A Pipeline-Parallel System for Depth-Recurrent Models

Yunjia Xi、Jiarui Qin、Di Yin、Xing Sun · Tencent Youtu Lab · ICLR 2027 · arXiv 2611.30581v1 · 2026-11-23

[本地 PDF，18 页](paper.pdf) · [arXiv](https://arxiv.org/abs/2611.30581v1) · [中文阅读笔记](01-Loop-PP-Recurrent-Pipeline.md) · [分类索引](../README.md)

Loop-PP 为重复使用同一组 Transformer 层的模型生成流水线调度与通信指令。它把“第几次访问一个阶段”与“参数实际放在哪张卡上”分开表示，保留共享参数语义，同时避免复制整套层。

用户于 2026-12-19 告知论文已被 ICLR 2027 录用，按此更新目录和会议标注。本地 PDF 仍为 arXiv v1，文件已核对标题、页数和 SHA-256。本次未找到明确的作者代码入口。

[02 · Looped 模型使用 FSDP 时，为什么同一份参数可能反复传输？](02-Looped-FSDP-Problem.md)
