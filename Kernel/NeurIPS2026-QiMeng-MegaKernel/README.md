# QiMeng-MegaKernel: LLMs Optimizing LLM Inference via Automated MegaKernel Generation

Weiqiang Xiong 等 · NeurIPS 2026 Poster · Sydney #S1506

[本地 PDF](paper.pdf) · [OpenReview](https://openreview.net/forum?id=NYcBKCjBjb) · [NeurIPS 海报](https://neurips.cc/virtual/2026/poster/153146)

## 为什么把多个算子合进一个内核？

逐 token 解码时，许多小内核依次启动。每次启动都有开销，中间结果也可能在算子之间反复读写。把多个操作合进一个 CUDA 内核可以减少这些成本，但不同模型和 GPU 对应的融合方案各异，直接生成整段代码也很难定位错误。

QiMeng 用融合指令描述可以组合的操作。模型先规划融合方式，再为指令生成参考实现和 CUDA 代码。分层检查让生成过程可以定位局部错误，修正后再验证组合结果。

## 如何读表 3

Qwen3-0.6B 在 H100 上的单 token 推理耗时为 QiMeng 0.861 ms、MPK 1.392 ms、SGLang 1.810 ms、vLLM 2.792 ms。按同一列总耗时计算，QiMeng 相对 vLLM 约快 3.24 倍。摘要中的 5.04 倍是跨配置报告的最高值。

## 文件来源

OpenReview 直接下载触发浏览器验证。本地保存[公开镜像](https://pdfs.potentialhedge.com/pdf/8f4bb3e762f700669e7b597dd3f8561561f5b582fda99230e0d001141d8dabe9.pdf)中的投稿 PDF。文件 SHA-256 与该论坛对应的 PotentialPaper 仓库历史提交 c54d592 中的 Git LFS 记录一致。
