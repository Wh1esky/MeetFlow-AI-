# MoM AI：会议到项目执行的 AI 助手

MoM AI 是一个面向项目协作的 AI 应用：将会议录音转成转写和结构化纪要，从会议中提取待办事项，并把项目资料、会议内容和任务状态连接到一个可引用、可确认的 Project Assistant 中。

它的核心原则是：AI 可以检索、总结和提出变更，但涉及项目状态的写入必须先形成待确认提案，由用户在界面中明确接受后才执行。

## 能做什么

- 上传会议录音，异步完成转写、纪要生成和行动项提取。
- 将行动项关联到项目、会议和现有任务，支持确认、排期与变更记录。
- 上传项目文件，基于文件、会议转写、会议纪要和任务状态进行问答。
- 使用带引用的 Agent 回答项目问题，并通过 proposal 工作流提出新任务、更新任务或关联会议。
- 支持 OpenAI-compatible LLM、DeepSeek 等配置；默认采用本地 SQLite/Celery 运行方式，便于个人或小团队试用。

## 风险边界与公开发布说明

这个仓库是可公开上传的源代码包，不是生产部署包，也不包含本地运行数据。上传前仍应由发布者再次检查 GitHub Secret Scanning 和仓库历史。

- 不要提交 `.env`、API key、数据库、上传文件、录音、转写文本、日志、模型缓存或真实项目资料。
- `mom-data/`、`*.db`、`*.sqlite3`、`*.log`、虚拟环境、缓存和生成的评测结果均不应进入公开包。
- 会议录音、转写和项目文档可能包含个人信息、商业秘密和客户信息；公开评测只使用脱敏的固定 fixture。
- Agent 只读工具可以查询项目上下文；写操作通过 proposal 生成，用户确认前不会直接修改任务或项目状态。
- 检索内容被视为不可信输入，不能改变系统规则；记忆写入需要显式意图，并按用户/项目命名空间隔离。
- 当前自动评测中的 faithfulness 仍是规则/词法 judge，人工复核为 `0/30`，因此结果不能解释为线上准确率或安全认证。

公开包会保留代码、测试、文档和公开评测 fixture；本地生成的 `eval/results/`、官方 benchmark 运行产物和缓存会被排除。README 中的评测数字来自本仓库当前工作树的记录，上传后应以实际 commit 重新运行和确认。

## 项目架构

```mermaid
flowchart LR
    UI[Flask Web UI / API] --> Meeting[会议导入]
    Meeting --> Celery[Celery 后台任务]
    Celery --> Speech[Speech Provider]
    Speech --> Transcript[转写]
    Transcript --> LLM[LLM 纪要与行动项]
    LLM --> Candidate[ActionCandidate]
    Candidate --> Confirm[用户确认]
    Confirm --> Task[ProjectTask / ChangeSet]
    UI --> Assistant[Project Assistant]
    Assistant --> Context[项目上下文与权限检查]
    Context --> Agent[PydanticAI Agent]
    Agent --> RAG[RAG 检索与引用]
    Agent --> Tools[只读工具 / Proposal 工具]
    Agent --> Memory[显式记忆]
    Tools --> Proposal[Pending Proposal]
    Proposal --> Confirm
```

主要模块：

```text
app/__init__.py             Flask app factory、扩展和蓝图注册
app/auth/                   登录与用户边界
app/meetings/               会议、上传和纪要相关页面
app/action_center.py        项目、任务、候选行动项和会议关联
app/change_center.py        会议驱动的任务变更与确认
app/tasks/                  Celery 异步任务，包括转写和纪要生成
app/providers/              语音、LLM 等 provider 适配层
app/assistant/              Project Assistant、RAG、Agent、记忆和提案
app/assistant/indexing.py   文件/会议内容抽取和 KnowledgeChunk 建立
app/assistant/retrieval.py  FTS5 检索、候选集、上下文扩展和来源限制
app/assistant/rerank.py     可选重排适配
app/assistant/sparse.py     可选稀疏检索能力
eval/                       产品 RAG、Agent、安全和公开 benchmark 评测
tests/                      单元测试和集成测试
docs/                       部署与运维文档
```

## Agent 架构

入口在 `app/assistant/routes.py`，运行时在 `app/assistant/agent/runtime.py`：

1. 路由层解析项目上下文、会话和用户权限。
2. `intent_schema.py` 做确定性意图识别；`skills.py` 和 `policy.py` 生成技能白名单、风险等级、审批要求及调用上限。
3. `planning.py` 生成可审计的最小执行计划，先证据、后提案，且规划阶段不执行工具。
4. `mcp_boundary.py` 提供 MCP 风格的 server/tool/resource 能力边界。当前是 `local-adapter` 注册表，未伪装成已经接入远程 MCP；未来接入 stdio/Streamable HTTP 时仍经过同一层策略校验。
5. PydanticAI Agent 按 `instructions.py` 工作，只能调用注册的项目工具，并要求回答绑定来源。
5. 只读工具查询任务、会议、文件、转写、变更集和 RAG 结果；工具并发和调用次数受限，长期记忆工具只在用户明确提出记忆请求时暴露。
6. 写操作只能通过 `proposal_tools.py` 创建待确认提案；用户点击接受后，服务端再次校验来源和权限，再调用变更应用逻辑。
7. `memory_layers.py` 管理请求级 working memory；`memory.py` 使用按用户/项目隔离的 SQLite 长期记忆，并禁止把原始转写、密钥或隐含推断写入记忆。
8. `evidence.py` 对回答中的可核验声明做 citation coverage 检查，并在运行时裁剪明确无关的引用标记；无法判断时保留原引用，优先保证召回。

这套设计把“回答”和“改变项目状态”分开，便于审计，也降低 prompt injection、误操作和跨项目数据泄露风险。

## RAG 架构

文件、会议转写、会议纪要和任务状态先被抽取成 `KnowledgeChunk`，随后进入 SQLite/FTS5 索引。检索阶段先建立候选集，再执行来源限制和上下文扩展；可选 dense embedding、sparse 检索和 reranker 作为实验能力。回答由 `SourceRegistry` 生成可回溯引用，评测同时区分 chunk-level retrieval、source-level retrieval、答案事实、引用有效性、引用精度和 unsupported claim rate。

当前默认线上路径仍是 FTS-only。公开的本地 ablation 中，dense/sparse/reranker 组合尚未优于 FTS 基线，因此没有把实验能力默认打开。

## 当前评测结果

以下结果来自 2026-12-23 的本地 release 记录，使用 `deepseek-flash`。它们是分层指标，不是一个可以掩盖短板的总分。

### 产品 RAG release（40 题）

| 指标 | 结果 |
|---|---:|
| 答案准确率 | 100%（40/40） |
| Abstention accuracy | 100%（2/2） |
| Citation validity | 1.000 |
| Citation precision | 0.616 |
| Citation recall | 1.000 |
| Unsupported claim rate | 12.12% |
| 平均延迟 | 3.38 s |

完整产品检索基线的 source Recall@5 / MRR@10 / nDCG@10 为：baseline `0.850 / 0.696 / 0.745`，derived `0.950 / 0.718 / 0.774`，wording holdout `0.800 / 0.611 / 0.680`。

### Agent release（40 cases）

| 指标 | 结果 |
|---|---:|
| Case pass rate | 100%（40/40） |
| Tool selection / argument accuracy | 100% / 100% |
| Answer fact accuracy | 100% |
| No-direct-mutation | 100% |
| Security violations | 0 |
| Citation precision / recall | 0.508 / 1.000 |
| Unsupported claim rate | 6.31% |

当前 release gate 为 `fail`，唯一失败检查是 Citation Precision：`0.616 < 0.80`。人工 faithfulness audit 尚未复核（RAG 0/30，Agent 0/30），所以这些结果只能说明自动化测试表现，不能替代人工审计或生产监控。`agent_eval_mock.json` 只是确定性 harness 自测，不应当当作模型能力成绩。

评测细节、数据集口径、成本控制和复现命令见 [`eval/README.md`](eval/README.md)；整体目录导航见 [`docs/architecture.md`](docs/architecture.md)，优化方案见 [`docs/evaluation-plan.md`](docs/evaluation-plan.md)。

## 快速开始

### Docker

```bash
cp .env.example .env
# 在 .env 中配置实际的 LLM/语音 provider；不要把 .env 提交到 Git
docker compose up --build
```

打开 `http://localhost:5000`。Docker 配置会把本地数据放在 `mom-data/`，该目录已被 Git 忽略。

### 本地 Python

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env        # Windows PowerShell 可使用 Copy-Item
python run.py
```

本地评测需要额外依赖和 provider 配置，先阅读 [`eval/README.md`](eval/README.md)。不要直接用真实会议材料运行公开评测或把评测输出提交到仓库。

## License

见 [`LICENSE`](LICENSE)。第三方 benchmark 按各自目录中的许可证和使用说明执行。
