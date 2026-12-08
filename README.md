# agent-harness

一个从零自研的轻量 Agent 运行时：模型调用、工具循环、MCP 工具接入、上下文工程、权限护栏、证据式引用校验、Trace 回放和评测。不依赖 LangChain、LangGraph 等 Agent 框架。

场景是技术文档问答。Agent 在 FreshStack LangChain 语料（49,505 个文档块）上自己决定怎么检索，与单次 RAG 在同一批题上配对比较。

## 结果：TEST150（150 道留出题，配置冻结后只跑一次）

![TEST150 结果](docs/img/test150.svg)

| 条件 | 说明 | 答案要点覆盖率<br>主评审 | 第二评审 | 每题 token | 每题模型调用 |
|---|---|---|---|---|---|
| D0 | DocsGPT 原生 RAG（复现）：稠密检索前 6 条 + DocsGPT 默认提示词 | 0.745 | 0.653 | 8.1k | 1.0 |
| R0 | 单次 RAG：混合检索前 10 条，装箱 4k token | 0.652 | 0.602 | 6.9k | 1.1 |
| R0-wide | 单次 RAG，读得和 Agent 一样多：前 20 条，装箱 12k | 0.722 | 0.626 | 18.5k | 1.1 |
| A1 | Agent，只有混合检索 | 0.778 | 0.724 | 26.3k | 3.6 |
| **A2** | **Agent，3 个检索工具（主系统）** | **0.822** | **0.714** | 26.4k | 3.8 |
| A2-tight | A2，上下文预算 8k（压缩会触发） | 0.824 | 0.677 | 19.4k | 3.8 |

| 配对比较（150 题） | 主评审 | 第二评审 |
|---|---|---|
| A2 − R0 | **+0.172** [+0.110, +0.236] | **+0.114** [+0.057, +0.175] |
| A2 − R0-wide | **+0.100** [+0.044, +0.160] | **+0.091** [+0.036, +0.146] |
| A2 − D0 | **+0.078** [+0.024, +0.133] | **+0.063** [+0.009, +0.123] |
| A1 − A2 | −0.045 [−0.097, +0.004] | +0.009 [−0.038, +0.055] |
| A2-tight − A2 | +0.001 [−0.050, +0.055] | −0.038 [−0.084, +0.005] |

- **Agent 答得更全，而且不只是因为读得多。** A2 − R0 两个评审都显著（加粗 = 区间不含 0）；给单次 RAG 同样的阅读量（R0-wide），A2 仍高约 0.1。代价是 token 3.8 倍、延迟 2.2 倍（17.9 秒对 8.2 秒）。
- **和 DocsGPT 原生 RAG 的复现（D0）比也更高，而且结论都有出处。** D0 本身比 R0 高，因为它的提示词允许文档不够时用模型自身知识作答：150 个答案里 51 个没有任何引用。在"每条结论都要引用取回过的文档"的约束下，A2 是唯一比 D0 更高的条件（第二评审下刚过线，见结果文档第 9 节）。
- **上下文压缩省 token 不省钱，多给工具也不是提升来源。** 预算压到 8k 时 150 次里 125 次触发观察遮蔽压缩，token 少 26%，质量无可测差别，但额度只少 3%（推测破坏了网关的前缀缓存）。只有搜索工具的 A1 和 A2 没有可测差别：收益来自"多轮检索、自己决定查什么"的循环。

答案要点覆盖率：评审逐条判断答案覆盖了人工标注的哪些要点，取覆盖比例。主评审是 `deepseek-v4-pro`（与被测模型相同），第二评审是另一个模型 `deepseek-v4.1-flash`，两者一致性：898 条记录上 0–3 分的 Spearman 相关 0.70，相差不超过 1 分的占 98%，要点覆盖率的 Pearson 相关 0.74；第二评审整体更严，但除 A1 − A2 外，所有对比的方向一致。区间是同一批题目配对、重采样 2,000 次的 95% bootstrap 区间。

详细结果、胜/平/负和失败分析：[docs/RESULTS_TEST150.md](docs/RESULTS_TEST150.md)。冻结的配置和选条件的理由：[docs/FREEZE.md](docs/FREEZE.md)。调参过程中发现并修复的问题：[docs/FAILURE_ANALYSIS_DEV53.md](docs/FAILURE_ANALYSIS_DEV53.md)。

## 演示

**演示视频**（5 分 40 秒，中文配音和字幕）：[docs/video/agent-harness-demo.mp4](docs/video/agent-harness-demo.mp4)。按实际使用顺序走一遍：启动服务 → 网页问答（Agent 时间线、引用校验、点开原文）→ 同一问题对照单次 RAG → 上传自己的文件建库并提问 → 命令行建库与问答 → 评测与报告 → Trace 回放与离线测试 → 对照实验与代价。网页部分是真实操作、真实模型调用，等待模型的片段加速播放并标出实际用时。视频由脚本自动录制和合成，见 [scripts/demo_video](scripts/demo_video/README.md)。

![网页界面](docs/img/web-ui.png)

`harness serve` 启动本地网页：实时显示每次模型调用和工具调用（参数、耗时、取回的文档），答案流式输出，引用编号和来源卡片都能点开看原文。侧栏可以上传自己的文件建知识库，建完自动切换过去，答案只引用你的文件。

## 架构

```
CLI (probe / ask / tool / ingest / serve / eval / rejudge / report / replay)
 └─ Agent 循环 ─┬─ 模型客户端：OpenAI 兼容 tool calling，SSE 流式输出，限流、重试、成本账本
                ├─ 上下文管理：token 预算，工具结果截断（保留 doc_id），观察遮蔽压缩
                ├─ 工具注册表：JSON Schema 校验，风险分级
                ├─ 权限与护栏：read-only / ask / auto，工具结果按不可信数据隔离，先检索再作答
                ├─ 证据账本：答案只能引用本次运行实际取回过的文档
                └─ Trace：每次运行一个 JSONL，可离线确定性回放
       │ MCP (stdio)
       ├─▶ 检索 MCP Server：hybrid_search（Dense + BM25 + RRF）· exact_lookup · read_evidence
       │     索引可以是评测语料，也可以是 `harness ingest` / 网页上传建的自有知识库
       └─▶ 任意外部 MCP Server（配置文件 mcp_servers，如官方 filesystem server）
网页 serve：标准库 HTTP + SSE，无前端构建；知识库上传、后台建索引、热切换
```

| 模块 | 文件 |
|---|---|
| Agent 循环与停止条件 | `src/agent_harness/agent.py` |
| 单次 RAG 基线（R0 / R0-wide） | `src/agent_harness/baseline.py` |
| DocsGPT 原生 RAG 复现（D0） | `src/agent_harness/docsgpt_baseline.py` |
| 模型客户端 / 测试用假模型 | `src/agent_harness/llm/` |
| 限流 / 成本账本 | `src/agent_harness/runtime/` |
| 工具注册、校验、MCP 客户端、工作区工具 | `src/agent_harness/tools/` |
| 上下文工程 | `src/agent_harness/context.py` |
| 权限与注入防护 | `src/agent_harness/security.py` |
| 引用校验 | `src/agent_harness/evidence.py` |
| Trace 与回放 | `src/agent_harness/trace.py`、`replay.py` |
| 检索 MCP Server、建索引 | `src/agent_harness/retrieval/` |
| 评测：评分、并行可续跑执行器、配置指纹、重评、配对报告 | `src/agent_harness/eval/` |
| 网页界面与知识库管理 | `src/agent_harness/web/` |

## 关键设计

- **停止条件**：校验通过的最终答案 · 步数上限 · 工具调用上限 · 重复调用上限 · 模型调用上限 · 成本预算。前三种达到时不直接判失败，而是用 `tool_choice="none"` 要求模型基于已有证据作答。
- **引用是硬约束**：Harness 自己记录每次运行取回过哪些 `doc_id`。答案引用了没取回过的文档，会被打回重写一次，仍不合格就标记为 `invalid_citations`。旧的工具结果被压缩掉以后，证据账本里的记录仍在，引用照样有效。
- **先检索再作答**：模型一次工具都没调就想作答时，打回一次，要求先检索。这条是 DEV53 失败分析发现的：不检索就作答，引用校验找不到可引用的文档，只能判拒答。
- **上下文工程**：工具结果超出上限（3,000 token）时只缩短预览，所有 `doc_id` 都保留，模型随时可以用 `read_evidence` 重读。对话超过预算的 75% 时用"观察遮蔽"压缩：旧结果换成 doc_id 清单，不额外调用模型。A2-tight 条件把预算压到 8,000，用来量化压缩的效果。
- **注入防护**：工具输出包在 `<tool_result trust="untrusted">` 里，正文中的闭合标签会被转义，系统提示声明其中内容只是数据。伪造的引用会被证据账本拦下。
- **接入外部 MCP**：在 `mcp_servers` 里配置任意 stdio MCP Server，它的工具会自动注册进 `general` 模式。工具重名时加 `<server>__` 前缀；风险等级读取 MCP 的 `readOnlyHint` 注解，没有声明的按"有副作用"处理。某个 Server 启动失败只记一条警告。
- **最小权限**：只读模式下根本不提供写入类工具；`ask` 模式在没有人工确认时一律拒绝。
- **评测可信度**：DEV 调参、TEST 只跑一次；`run_meta.json` 记录配置指纹，改了配置再续跑同一个目录会被拒绝；评审失败按缺失值处理，不算 0 分；两个不同模型做评审；所有比较都配对并给 bootstrap 区间。`--workers N` 并行，任何一个 worker 遇到限流，全部一起冷却。

## 使用

代码放在[知源](https://github.com/a1958749/zhiyuan-rag)仓库的 `agent-harness/` 目录里：`git clone https://github.com/a1958749/zhiyuan-rag.git`，然后 `cd zhiyuan-rag/agent-harness`。下面的命令都在这个目录下运行。

```powershell
# 安装（Python 3.11+）
python -m venv .venv
.venv\Scripts\pip install -e ".[retrieval,dev]"

# 测试：不联网、零费用（114 个，含真实 MCP 子进程；CI 配置见 .github/workflows/tests.yml，矩阵为 Ubuntu/Windows × Python 3.11/3.12）
.venv\Scripts\python -m pytest

# 密钥只从环境变量读取
$env:HARNESS_API_KEY = "<your key>"

# 测接口：是否支持 tool calling、真实延迟、是否限流
.venv\Scripts\harness -c configs/88token.json probe --rounds 2

# 直接调用检索工具（不调用模型，零费用）
.venv\Scripts\harness -c configs/88token.json tool hybrid_search '{\"query\": \"RecursiveCharacterTextSplitter chunk overlap\", \"k\": 5}'

# 问一个问题（流式输出）
.venv\Scripts\harness -c configs/88token.json ask "How do I persist a FAISS vector store and load it again?"

# 网页界面（默认 http://127.0.0.1:8765）
.venv\Scripts\harness -c configs/88token.json serve --open

# 用自己的文件：建索引，然后在这个库上提问
.venv\Scripts\harness -c configs/88token.json ingest D:\my-notes --out indexes/my-notes
.venv\Scripts\harness -c configs/88token.json ask "部署前要做哪些检查？" --index indexes/my-notes

# 评测（可续跑、可并行），然后出分析表和结果图
.venv\Scripts\harness -c configs/88token.json eval --split dev --conditions R0,A2 --workers 4 --out runs/dev
.venv\Scripts\python scripts/analyze_run.py runs/dev -c configs/88token.json
.venv\Scripts\python scripts/plot_results.py runs/dev --out docs/img/dev.svg

# 回放某次运行（离线）
.venv\Scripts\harness replay runs/dev/traces/A2/<run>.jsonl --rerun
```

检索依赖本地 GPU 向量服务（Qwen3-Embedding-0.6B，端口 8093）。没有 GPU 时，`ingest --embedder hash` 可以用哈希向量建小型知识库。操作手册见 [docs/PROGRESS.md](docs/PROGRESS.md)。

## 评测条件

| 条件 | 说明 |
|---|---|
| D0 | DocsGPT 原生 ClassicRAG 的复现：稠密检索前 6 条 + DocsGPT 默认提示词，不校验引用（同一索引、模型和评审；冻结后加跑，只跑 TEST150） |
| R0 | 单次 RAG：`hybrid_search` 一次，前 10 条按 4,000 token 装箱后回答 |
| R0-wide | 单次 RAG，阅读量和 Agent 相当：前 20 条，装箱 12,000 token |
| A1 | Agent，只开放 `hybrid_search` |
| A2 | Agent，开放 `hybrid_search` + `exact_lookup` + `read_evidence` |
| A2-tight | A2，上下文预算 8,000 token，压缩真正触发 |
| A2-ctx | A2 去掉截断和压缩（只在 DEV53 v2 上做过消融） |
| general | 非评测条件：工作区工具 + 检索 + 外部 MCP，不强制引用 |

## 限制

- 主评审和被测模型是同一个模型，可能偏向自己的回答；第二评审是另一个模型，但两者都不能替代人工评分。
- DEV53 用来调过参数，那上面的数字偏乐观；结论以 TEST150 为准。
- 只测了一个语料（LangChain 生态）和一个被测模型（deepseek-v4-pro），结论未必能推广。
- 网关按时段计价，额度只在同一次运行内部可比；跨运行比较用 token 和调用次数。token 预算用 `cl100k_base` 估算。
- 约一半的 Agent 答案开头有一句过渡语（如 "I have enough to answer…"），不影响评分但影响观感；提示词是冻结后才发现的，没有改。
- 要点覆盖率不衡量忠实度：凭模型自身知识答对和凭证据答对，得分一样（D0 就是例子）。A2 的答案也比 R0 长约 23%，没有控制长度。
- D0 是冻结后加跑的外部参照，没有调过；只复现了 DocsGPT 的检索方式和提示词，向量模型、切块和语料都用本项目的。
- TEST150 有 2 次运行因 Windows 文件占用崩溃（已修复），按缺失值处理，没有重跑。
- 自建知识库只支持文本类文件；PDF 需要另装 `pypdf`。网页只监听本机，同一时间只跑一个问题，没有鉴权。
- 检索部分沿用我之前 DevSupport 实验中的分词器、索引格式和指标定义；其余模块均为本项目新写。
