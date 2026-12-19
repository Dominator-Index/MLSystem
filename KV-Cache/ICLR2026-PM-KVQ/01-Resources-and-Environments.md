# 01 · PM-KVQ / DynamicKV 数据与运行环境

资源准备日期：2026-12-19。大文件、评测仓库与环境统一保存在 `/usr/data/kv-cache-resources`。本文记录本机准备状态，不代表已复现论文结果。

## 1. 模型

| 模型 | 本地路径（相对资源根目录） | HF revision |
|---|---|---|
| DeepSeek-R1-Distill-Qwen-7B | `models/DeepSeek-R1-Distill-Qwen-7B` | `916b56a44061fd5cd7d6a8fb632557ed4f724f60` |
| Qwen3-8B | `models/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` |

来源：[DeepSeek 官方模型](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B)、[Qwen 官方模型](https://huggingface.co/Qwen/Qwen3-8B)。下载使用 HF mirror，包含模型权重、tokenizer 和配置。权重已全部下载，七个分片均通过官方 LFS SHA-256 校验。

## 2. 数据和评测

下表路径均相对于资源根目录。PM-KVQ 的实验设置见[论文](paper.pdf)，DynamicKV 的设置见[论文及附录 D](../ICLR2027-DynamicKV/paper.pdf)。

| 用途 | 本地目录 | 已准备内容 |
|---|---|---|
| 数学推理 | `datasets/AIME` | AIME 2024、2025 各 30 题，含答案，来自 PM-KVQ 官方仓库 |
| 数学推理 | `datasets/CMIMC/cmimc_2024` | 30 题及答案，来自 PM-KVQ 官方仓库 |
| 数学训练/评测资源 | `datasets/MATH` | MATH train 7,500、test 5,000；DigitalLearningGmbH/MATH-lighteval |
| 数学评测 | `datasets/MATH-500` | HuggingFaceH4/MATH-500，500 题；与所存 MATH train 无完全相同的问题文本 |
| 代码评测 | `datasets/LiveCodeBench` | 官方 code_generation_lite 六个数据文件及加载脚本 |
| 指令遵循 | `datasets/IFEval` | google/IFEval 的 541 题 |
| 函数调用 | `datasets/BFCL-v4` | 指向 Gorilla 官方仓库数据，20 个 BFCL V4 数据文件，仓库内含评分器和答案 |
| Agent 评测 | `datasets/tau2-bench` | 指向官方 v1.0.1 数据，test 为 airline 20、retail 40、telecom 40，共 100 个任务 |
| PM-KVQ 校准 | `datasets/RedPajama-arxiv/train.parquet` | 1,510 条 arXiv 文本，可由官方校准函数采样 512 × 2,048 tokens |

### 2.1 LiveCodeBench 的日期范围

按 PM-KVQ 的日期范围 **2025-01-01 至 2025-04-06（含两端）**，从六个文件筛选并按平台和题号去重，得到 **182 题**：

```text
datasets/LiveCodeBench/pm-kvq-2025-01-01-to-2025-04-06.jsonl
```

不能直接将官方脚本的 `version="v6"` 当成这个子集：它选择的数据文件与此日期筛选并不相同。开始正式实验时，需要让评测入口明确读取上述文件。

### 2.2 DynamicKV 的 Agent 设置

τ²-bench 已固定到论文附录指定的 **v1.0.1**，代码在 `repos/tau2-bench-v1.0.1`，commit 为 `fc0055dc4e0a316c3f83133267fbd6faaa770992`。官方任务加载函数已成功加载三个领域的 100 个 test 任务。

BFCL 来自 `repos/gorilla`，commit 为 `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8`。DynamicKV 使用 multi_turn_base 与 agentic 任务组成的 **200 任务子集**，论文没有列出完整任务 ID。这里保存完整官方数据，尚不能声称精确恢复了作者的 200 任务选择。

Agent 环境和评分代码已安装；完整交互评测还需要配置所用模型服务及用户模拟器。当前没有调用付费模型接口或运行完整 Agent benchmark。

`datasets/tau2-bench-hf-snapshot` 是额外保存的 HF 数据快照，不是论文指定版本的正式入口；正式入口为 `datasets/tau2-bench`。

### 2.3 校准数据来源限制

原始 `togethercomputer/RedPajama-Data-1T-Sample` 下载入口返回 404，因此使用社区备份 `liang2kl/RedPajama-Data-1T-Sample-Backup`，revision 为 `c2c1504dcb5887121b04787e36055e32aeb9017c`。

从其首个 parquet 分片按原顺序提取具有 arXiv 元数据的前 1,510 条记录。已经通过官方 `get_calib_redpajama` 验证，可以获得 512 条、每条 2,048 tokens 的校准输入；但没有证据证明这些记录与论文作者的校准样本逐条相同。原始分片保存在 `datasets/RedPajama-sample-source`。

## 3. 环境和启动

```bash
# DeepSeek / Qwen2 系列 + PM-KVQ
source /usr/data/kv-cache-resources/activate.sh pm-kvq

# Qwen3 原始模型
source /usr/data/kv-cache-resources/activate.sh qwen3

# BFCL
source /usr/data/kv-cache-resources/activate.sh agents
bfcl --help

# 论文指定的 tau2 v1.0.1
source /usr/data/kv-cache-resources/activate.sh tau2
tau2 --help
```

| 环境 | Python | 核心版本与用途 |
|---|---|---|
| `pm-kvq` | 3.10.12 | torch 2.5.1+cu124、transformers 4.49.0、datasets 3.3.2 |
| `qwen3` | 3.10.12 | torch 2.5.1+cu124、transformers 4.51.3、datasets 3.3.2 |
| `agents` | 3.10.12 | BFCL 官方源码可编辑安装，独立依赖环境 |
| `tau2` | 3.12.10 | tau2 1.0.1 官方源码可编辑安装 |

激活脚本清除所有名称含 proxy 的环境变量，并设置用户指定的 PyPI/HF 镜像。它不保存访问 token。完整已安装版本保存在资源目录的 `requirements-<环境名>.txt`。

两个模型环境均安装 PM-KVQ 官方源码。原仓库的打包配置没有完整发现命名空间包，因此在各环境的 `site-packages/pm_kvq_source.pth` 中登记 `/usr/data/PM-KVQ`；没有修改官方算法源码。

RotateKV 依赖的 `fast-hadamard-transform==1.0.4.post1` 已从官方 Git tag 编译，源码在 `repos/fast-hadamard-transform`。本机使用 `/opt/miniforge3/envs/DGO` 的 CUDA 编译工具链，构建日志为 `fast-hadamard-build.log` 和 `fast-hadamard-qwen-build.log`。初始化脚本不是完整的跨机器一键安装器：CUDA 扩展编译还依赖本机 CUDA/Python 头文件路径。

IFEval 官方评分源码位于 `repos/instruction_following_eval`；激活脚本会加入 Python 搜索路径。NLTK 数据位于 `/home/sys-update/.local/share/kv-cache-nltk-data`。

## 4. 验证范围

四套环境的 `uv pip check` 均通过。功能验证已通过：

- PM-KVQ：小型 Qwen2 上 original、KIVI、MiKV 的 prefill 和连续 decode。
- PM-KVQ：fake quantization 路径，以及真量化缓存的追加和低比特打包。
- 官方校准函数：512 × 2,048 tokens 的输入采样。
- Qwen3：小型模型的 prefill/decode；两个模型环境的 Hadamard CUDA 扩展检查。
- IFEval：541 条输入读取、25 类指令注册、关键词评分的正反例。
- BFCL 与 tau2：命令行启动；tau2 官方 test 任务加载。

两个完整模型均已在离线模式下加载 BF16 权重，通过有限 logits 检查，并完成 8 tokens 的 greedy generation：

| 模型 | 测试峰值 allocated 显存 | 结果 |
|---|---|---|
| DeepSeek-R1-Distill-Qwen-7B | 14.25 GiB | 通过 |
| Qwen3-8B | 15.27 GiB | 通过 |

这里的显存仅对应很短的冒烟测试，不能用作 32K 上下文容量估计。脚本为 `smoke_model.py`，日志为 `smoke-DeepSeek-R1-Distill-Qwen-7B.log` 和 `smoke-Qwen3-8B.log`。

例如验证 DeepSeek：

```bash
source /usr/data/kv-cache-resources/activate.sh pm-kvq
CUDA_VISIBLE_DEVICES=2 python /usr/data/kv-cache-resources/smoke_model.py \
  /usr/data/kv-cache-resources/models/DeepSeek-R1-Distill-Qwen-7B
```

PM-KVQ 检查脚本为资源根目录的 `smoke_pmkvq.py`，日志为 `smoke-pmkvq.log`。校准日志中的 tokenizer 超长提示发生在完整文档编码时；校准函数随后裁成 2,048 tokens，检查没有将完整超长文档送入模型。

这些检查确认基础运行链路，不代表已获得论文精度。PM-KVQ 官方模型接入针对 Llama/Qwen2，**Qwen3 原始模型能运行不等于 PM-KVQ 已适配 Qwen3**。仓库还存在 RTN 命令行选项与分派入口不一致的问题；此次准备没有改写它。

## 5. 文件归属

模型权重、数据、虚拟环境保存在 `/usr/data`，不提交到笔记仓库。模型配置与数据所需的 JSON 保留，它们是运行依赖。本文与资源入口随 MLSystem 提交，方便找到本机资源。
