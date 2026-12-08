# DynamicKV baseline 归档校验

归档日期：2026-12-08。范围为 DynamicKV §5.1 的三个直接实验 baseline。

## 01 完成情况

| 项目 | 结果 |
|---|---|
| 分类 | 1 个，DynamicKV 直接实验 baseline |
| 清单记录与论文目录 | 3 条记录，3 个目录 |
| 原生 PDF | 3 份 |
| 网页打印 PDF | 0 份 |
| 有效 PDF | 3/3 |
| 缺失或无效文件 | 0 |
| pdfinfo 失败 | 0 |
| 标题匹配待处理项 | 0 |
| 临时下载文件 | 0 |
| 总字节数 | 8,406,652 bytes，约 8.02 MiB |

三篇均从 Tutorial 中既有的原生 PDF 归档复用，保留原文件，没有重复下载。已逐份核对首页标题、`%PDF-` 标识、`pdfinfo`、文件字节数和 SHA-256，并确认新副本与原文件哈希一致。

## 02 文件与哈希

| 方法 | 页数 | 字节数 | SHA-256 |
|---|---|---|---|
| [KIVI](ICML2024-KIVI/README.md) | 13 | 1,979,912 | `205965fbe86d1f0e3194dc88f47d830b1fa73a47ebeb2cb9a8e8351454e999b6` |
| [MiKV](arXiv2024-MiKV/README.md) | 21 | 5,581,757 | `dec91fa435e63c57ee62e52b4a27bbbef55a203020f88ca00d4bfd1351c1fee2` |
| [PM-KVQ](ICLR2026-PM-KVQ/README.md) | 20 | 844,983 | `a130b21e2b28debfa52f183259c5d977b339c6341f0fa0b818d1977dcf133fbc` |

PDF 位于各目录的 `paper.pdf`，按本次归档约定仅保留在本地。公开仓库同步来源、阅读笔记和校验信息，原文下载链接见各篇 README。

## 03 可复查记录

- [CSV 清单](dynamickv-baselines.csv)：方法、年份、标题、来源、路径、大小、页数和哈希。
- 本地机器清单：`dynamickv-baselines.manifest.jsonl`。
- 本地机器校验汇总：`download_summary.json`。
- JSON/JSONL 依照仓库已有规则保留在本地，本文与 CSV 提供可提交的校验结果。

机器清单中的 `source_type=manual_pdf` 表示通过归档工具导入已有本地文件，文件本身都是原生论文 PDF。`reused_from` 记录原 Tutorial 路径，`resolved_pdf_url` 记录对应原文来源。

[返回 baseline 索引](README.md#02-dynamickv-的直接实验-baseline)
