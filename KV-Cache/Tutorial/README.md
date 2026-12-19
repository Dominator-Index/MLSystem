# KV Cache Tutorial

交互教程：[KV Cache Lab](https://dominator-index.github.io/tutorials/kv-cache/)

中英文教程包含 9 章、6 个交互实验、22 篇论文与 11 篇网页资料。页首的 **中文 / EN** 开关可以切换正文、图表说明、实验控件与阅读导引，保留当前实验参数和已读记录。网页适合演示和阅读，Markdown 与 CSV 用来记录来源、分类和维护说明。

[中文版](https://dominator-index.github.io/tutorials/kv-cache/?lang=zh) · [English](https://dominator-index.github.io/tutorials/kv-cache/?lang=en) · [完整参考文献](REFERENCES.md) · [BibTeX 下载](https://dominator-index.github.io/tutorials/kv-cache/references.bib)

独立专题 **02A · Prefill（预填充）**：[打开中英文专题页](https://dominator-index.github.io/tutorials/kv-cache/prefill.html)。包含请求分步演示、分块 prefill 演示、Prefill/Decode 对比、首 token 延迟与显存说明，以及对应参考资料。

图解专题 **01A · Attention share（注意力占比）**：[打开交互图](https://dominator-index.github.io/tutorials/kv-cache/attention-share.html)。从 token 的 softmax 权重计算 region 占比，并用可调分数、时间热力图和折线图解释 DynamicKV Figure 1 中的注意力变化。支持中英文与 SVG 下载。

## 01 · 学习路线

1. 因果 self-attention、Q/K/V 和历史状态不变性
2. Prefill 与增量 decode，缓存省去的计算和仍需支付的读取成本
3. 显存公式，MHA、MQA、GQA 与实际开销
4. FlashAttention、PagedAttention、批处理与 offloading
5. KV 量化、离群值、粒度和任务质量
6. DynamicKV 的预测信号、预算和可恢复残差
7. 严格前缀共享与 HeMeR 等结构化复用的条件
8. 分类阅读论文与工程教程
9. 最小代码验证和后续实验记录

第一轮论文顺序为 P01 Transformer、P02 MQA、P03 GQA、P05 PagedAttention、P06 KIVI、P07 MiKV、P10 PM-KVQ、P11 DynamicKV。

完整清单见 [READING_LIST.md](READING_LIST.md)。目录名保留编号、会议或版本、年份和方法名。DynamicKV 标记为 ICLR 2027 已录用，HeMeR 标记为 NeurIPS 2026 Oral。

## 02 · 目录

- `Papers/01-Foundations`：3 篇基础论文
- `Papers/02-Systems`：2 篇系统论文
- `Papers/03-Quantization`：7 篇量化相关论文
- `Papers/04-Eviction`：8 篇淘汰及混合压缩论文
- `Papers/05-Reuse`：2 篇复用相关论文
- `WebResources/`：11 篇网页的原始 HTML 快照与原创导读
- [Examples/kv_cache_reference.py](Examples/kv_cache_reference.py)：无外部依赖的两层因果 attention 正确性实验
- [catalog.csv](catalog.csv)：论文来源和阅读问题
- [annotations.en.csv](annotations.en.csv)：33 条资料的英文导读与阅读问题
- [references.csv](references.csv)：作者、原文记录、网页日期、访问日期和版本说明
- [REFERENCES.md](REFERENCES.md)：与正文编号对应的完整参考文献
- [scripts/sync_library.py](scripts/sync_library.py)：从 CSV 生成导读与网站资料列表
- `Site`：本机指向交互教程源码目录的软链接

论文 PDF、原创导读、来源链接、索引及代码一同提交到公共仓库。原始网页快照仅保存在本地。网页快照可能仍需要联网加载图片、脚本与样式。

## 03 · 网站与本机布局

网站仓库：`/usr/data/Dominator-Index.github.io`

工作区入口：`/usr/commondata/public/hf_hub/cc/awesome-exploration-rl/WebSite/Dominator-Index.github.io`

网页源码：`tutorials/kv-cache/`。该目录使用独立的静态 HTML、CSS 和 JavaScript，沿用个人主页的 GitHub Pages/Jekyll 部署，不依赖在线 LLM API。

在网站仓库根目录启动本地预览：

```bash
python -m http.server 8765
```

浏览器打开 `http://localhost:8765/tutorials/kv-cache/`。页面支持深浅主题、手机布局、资料筛选、阅读标记和打印/PDF。阅读状态仅保存在浏览器 localStorage。

## 04 · 内容与科学边界

KV Cache 保存与输入上下文相关的中间状态，供后续解码步骤复用。基础显存公式估算未分片的 K/V 载荷，完整显存需求还需计入权重、工作区和分配器开销。

2017 年 Transformer 提供架构基础，2019 年 MQA 明确分析增量解码的 K/V 带宽成本，2023 年 GQA 进一步研究共享 KV 头的折中。

DynamicKV 演示采用人为设置的需求、风险和等长 region，展示预算分配与残差恢复过程。所有容量比例与颜色变化都按页面声明的简化模型计算。恢复更高精度依赖额外副本、残差或重计算。

## 05 · 维护

修改 CSV 后更新网站数据与论文导读：

```bash
python scripts/sync_library.py --site /usr/data/Dominator-Index.github.io/tutorials/kv-cache
```

修改交互逻辑后运行网站目录里的 `validate.cjs`，再用浏览器检查交互和移动端布局。Python 示例可直接运行：

```bash
python Examples/kv_cache_reference.py
```

归档核验记录在本地 `Papers/manifest.jsonl` 与 `Papers/download_summary.json`。网页快照清单在 `WebResources/manifest.json`。这些 JSON 文件按 MLSystem 的现有忽略规则不提交。
