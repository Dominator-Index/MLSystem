#!/usr/bin/env python3
"""Generate numbered reading guides and website data from the local CSV catalogs."""
import argparse
import csv
import json
from pathlib import Path
from urllib.parse import quote

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--site', required=True, type=Path, help='Existing tutorials/kv-cache directory')
args = parser.parse_args()
if not args.site.is_dir():
    parser.error('--site must be an existing tutorial directory')
with (root / 'catalog.csv').open() as f:
    papers = list(csv.DictReader(f))
with (root / 'WebResources/catalog.csv').open() as f:
    web = list(csv.DictReader(f))
category_ids = {'01-Foundations':'foundations','02-Systems':'systems','03-Quantization':'quantization','04-Eviction':'eviction','05-Reuse':'reuse'}
category_names = {'01-Foundations':'01 · 基础原理','02-Systems':'02 · 推理系统','03-Quantization':'03 · 量化','04-Eviction':'04 · 淘汰与压缩','05-Reuse':'05 · 缓存复用'}
repo_base = 'https://github.com/Dominator-Index/MLSystem/tree/main/KV-Cache/Tutorial/'
resources = []
lines = ['# KV Cache 阅读清单', '', '论文 PDF 与网页 HTML 快照保存在本地。本页及网页教程提供原文链接和原创导读。会议和年份按已核对的版本记录，arXiv 年份不等于正式录用年份。', '', '建议第一轮顺序：P01 → P02 → P03 → P05 → P06 → P07 → P10 → P11。', '']
for cat, label in category_names.items():
    lines.extend(['## '+label, ''])
    for p in (x for x in papers if x['category'] == cat):
        rel = Path('Papers') / cat / (p['id']+'-'+p['slug'])
        folder = root / rel
        folder.mkdir(parents=True, exist_ok=True)
        cited = p['dynamic_ref'].lower() == 'true'
        lines.extend([f"### {p['id']} · {p['slug']}", '', f"**{p['title']}**", '', p['why'], '', '**阅读问题：** '+p['question'], '', f"[原文 PDF]({p['url']}) · [归档导读]({rel.as_posix()}/README.md)" + (' · DynamicKV 参考文献' if cited else ''), ''])
        guide = f"# {p['id']} · {p['title']}\n\n会议或版本：{p['venue']} {p['year']}\n\n[原文 PDF]({p['url']})\n\n## 为什么读\n\n{p['why']}\n\n## 带着这个问题读\n\n{p['question']}\n\n## 本地归档\n\nPDF 保存在本目录的 `paper.pdf`，不随本次教程导读发布到 GitHub。下载日期为 2026-12-07。大小、SHA-256、页数校验及标题匹配结果见 `Papers/manifest.jsonl` 与 `Papers/download_summary.json`，这两个元数据文件按仓库约定只保留在本地。\n\n" + ('本篇出现在所归档 DynamicKV 稿件的参考文献中。\n' if cited else '')
        if p['id'] in ['P11','P22']:
            guide += '\n原文来自先前核对的 OpenReview 对应公开镜像。本次复制已有有效 PDF，详细镜像来源保留在本地 manifest。\n'
        (folder/'README.md').write_text(guide.rstrip()+'\n')
        resources.append(dict(id=p['id'],kind='paper',category=category_ids[cat],title=p['title'],shortName=p['slug'],venue=p['venue'],year=int(p['year']),url=p['url'],why=p['why'],question=p['question'],dynamicRef=cited,archive=repo_base+quote(rel.as_posix())+'/README.md'))
lines.extend(['## 06 · 网页教程与工程资料', ''])
for w in web:
    cat = 'foundations' if w['category']=='01-Basics' else 'quantization' if w['category']=='02-Quantization' else 'reuse' if w['id'] in ['W07','W09'] else 'systems'
    rel = Path('WebResources')/w['category']/(w['id']+'-'+w['slug'])
    lines.extend([f"### {w['id']} · {w['title']}", '', f"{w['publisher']} · [原网页]({w['url']}) · [本地导读目录]({rel.as_posix()}/README.md)", '', w['why'], ''])
    resources.append(dict(id=w['id'],kind='web',category=cat,title=w['title'],shortName=w['slug'],venue=w['publisher'],year=None,url=w['url'],why=w['why'],question='',dynamicRef=False,archive=repo_base+quote(rel.as_posix())+'/README.md'))
(root/'READING_LIST.md').write_text('\n'.join(lines).rstrip()+'\n')
(args.site/'resources.js').write_text('// Generated from Tutorial/catalog.csv and WebResources/catalog.csv.\nwindow.KV_RESOURCES = '+json.dumps(resources,ensure_ascii=False,indent=2)+';\n')
print(f'Generated {len(papers)} paper guides and {len(web)} web-resource entries.')
