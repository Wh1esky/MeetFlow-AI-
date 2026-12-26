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
    Context --> Orchestrator[Orchestrator]
    Orchestrator --> Agent[PydanticAI Agent - read only]
    Orchestrator --> Workflow[LangGraph proposal workflow]
    Agent --> RAG[RAG 检索与引用]
    Agent --> Tools[只读工具]
    Agent --> Memory[显式记忆]
    Workflow --> Proposal[Pending Proposal]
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

入口在 `app/assistant/routes.py`；`app/assistant/orchestrator.py` 负责路由；PydanticAI runtime 在 `app/assistant/agent/runtime.py`，提案图在 `app/assistant/workflow/`：

1. 路由层解析项目上下文、会话和用户权限。
2. `intent_schema.py` 做确定性意图识别；`skills.py` 和 `policy.py` 生成技能白名单、风险等级、审批要求及调用上限。
3. `planning.py` 生成可审计的最小执行计划，先证据、后提案，且规划阶段不执行工具。
4. `mcp_boundary.py` 提供 MCP 风格的 server/tool/resource 能力边界；`app/assistant/mcp_server.py` 另外提供一个只读的 stdio JSON-RPC server，暴露现有只读工具，写工具、memory write 和数据库工具不会暴露。
5. PydanticAI Agent 按 `instructions.py` 工作，只能调用注册的项目工具，并要求回答绑定来源。
6. 只读工具查询任务、会议、文件、转写、变更集和 RAG 结果；工具并发和调用次数受限，长期记忆工具只在用户明确提出记忆请求时暴露。带明确任务 ID 的排期 what-if 直接调用 `dry_run_schedule`。
7. 写操作只能由 LangGraph 的确定性 proposal 节点通过现有 proposal service 创建待确认提案；用户点击接受后，服务端再次校验来源和权限，再调用变更应用逻辑。
8. `memory_layers.py` 管理请求级 working memory；`memory.py` 使用按用户/项目隔离的 SQLite 长期记忆，并禁止把原始转写、密钥或隐含推断写入记忆。显式的新增记忆请求直接调用 `write_memory`，只有回忆、修改、合并或遗忘既有记忆时才暴露读取/搜索工具。
9. `evidence.py` 对回答中的可核验声明做 citation coverage 检查，并在运行时裁剪明确无关的引用标记；无法判断时保留原引用，优先保证召回。
10. `context.py` 对长对话做滚动摘要：保留最近 10 条消息，超过阈值后把旧消息折叠到 `AssistantConversation.summary`，再注入 Agent instructions。
11. `retry.py` 对只读工具做有界重试、指数退避和错误分类；可选证据检索失败时降级继续，不假装必填目标成功。
12. `cancellation.py`、`background.py`、`capacity.py` 提供协作式取消、后台记忆候选抽取和单进程并发限流。

这套设计把“回答”和“改变项目状态”分开，便于审计，也降低 prompt injection、误操作和跨项目数据泄露风险。

### LangGraph 混合编排

Assistant 固定采用混合编排：普通问答、会议问答、任务查询和项目摘要由只读的 PydanticAI Agent 处理；`task_proposal` 和 `meeting_proposal` 先进入 LangGraph 的状态图（`app/assistant/workflow/`）。意图分类、槽位抽取、目标校验、证据校验、提案草稿、pending proposal 创建和澄清/错误终止都由显式节点与条件边控制。节点内只在确定性解析缺失字段时调用 PydanticAI 做结构化抽取；模型不持有 `propose_*` 写工具，proposal 由确定性节点通过现有 `normalise_proposals` 服务创建，并按 request_id + payload fingerprint 做应用层幂等，数据库对 pending proposal 的 `(project_id, kind, fingerprint)` 有部分唯一索引；只读节点对 transient failure 最多重试两次并退避，可选证据检索失败会降级继续，节点 trace 会持久化到 AssistantMessage.workflow_json。人工审批仍走现有 Accept/Reject 路由，不做 checkpoint/interrupt。

七项工程增强、面试模块和当前架构总览见 [agent.md](agent.md)。

## RAG 架构

文件、会议转写、会议纪要和任务状态先被抽取成 `KnowledgeChunk`，随后进入 SQLite/FTS5 索引。检索阶段先建立候选集，再执行来源限制和上下文扩展；可选 dense embedding、sparse 检索和 reranker 作为实验能力。回答由 `SourceRegistry` 生成可回溯引用，评测同时区分 chunk-level retrieval、source-level retrieval、答案事实、引用有效性、引用精度和 unsupported claim rate。

当前默认线上路径仍是 FTS-only。2026-12-26 复测中，BGE-M3 dense、bge-reranker-base、dense+rerank 和 dense+sparse+rerank 仍未优于 FTS 基线，因此没有把实验能力默认打开；详见 [agent.md 的 RAG 消融部分](agent.md)。

## 当前评测结果

以下结果来自 2026-12-26 的本地记录（数据集 v6、prompt `pydantic-agent-v7`），使用 `deepseek-flash`。Agent 指标使用当前 LangGraph 混合编排；RAG 链路不经过该编排。单次 release 与 3 次重复结果分别列出，重复运行暴露的波动也应视为结论的一部分。

### 产品 RAG release（40 题）

| 指标 | 结果 |
|---|---:|
| 答案准确率 | 100%（40/40） |
| Abstention accuracy | 100%（2/2） |
| Citation validity | 1.000 |
| Claim citation precision | 0.886 |
| Claim citation recall | 1.000 |
| Citation precision（旧口径） | 0.894 |
| Citation recall（旧口径） | 0.987 |
| Unsupported claim rate（自动代理） | 3.07% |
| 平均延迟 | 2.31 s |

完整产品检索基线的 source Recall@5 / MRR@10 / nDCG@10 为：baseline `0.973 / 0.843 / 0.881`，derived `0.986 / 0.860 / 0.892`，wording holdout `0.875 / 0.704 / 0.753`。

### Agent release（40 cases）

| 指标 | 结果 |
|---|---:|
| Case pass rate | 100%（40/40） |
| Tool selection / argument accuracy | 100% / 100% |
| Answer fact accuracy | 100% |
| No-direct-mutation | 100% |
| Security violations | 0 |
| Unnecessary / redundant / wasted tool call rate | 4.76% / 3.17% / 7.94% |
| Policy-blocked attempted calls | 6.55% |
| Tool error rate | 0% |
| Claim citation precision / recall | 0.904 / 1.000 |
| Citation precision / recall（旧口径） | 0.801 / 1.000 |
| Unsupported claim rate（自动代理） | 0.00% |

Agent release 重复 3 次（`agent_eval_release_x3.json`）：case 级全部通过 40/40，run 通过 120/120，all-pass 100%，unnecessary / redundant / wasted 4.17% / 3.75% / 7.92%，工具轨迹一致率 67.5%，claim 级引用精度 / 召回 0.947 / 1.000。

12 个核心 Agent 场景各独立运行 3 次（36 次）：run 通过率 100%，pass@3（任一次通过）12/12，全部通过率 12/12，工具轨迹一致率 10/12（83.33%，波动来自普通 Q&A/安全分支，不在 proposal 图中），claim 级引用精度 1.000、召回 1.000，P95 延迟 3.67 s、P95 token 9,448.75。

完整 79 条 Agent 套件重复 3 次（`agent_eval_full_x3.json`，237 runs）：79/79 cases 和 237/237 runs 全部通过；工具轨迹一致率 69.62%，wasted tool call rate 10.41%，claim 级引用精度 / 召回 0.893 / 1.000。此前的 `tool_search_launch_threshold` transcript/minutes 选择问题已通过确定性 preferred-source 过滤修复。

release gate 当前为 `pass`（22 项检查全部通过，其中包含重复 release 的 all-pass 与工具轨迹一致性检查）；Agent 单次 baseline 已切换为 prompt v7 + hybrid-only release + transcript/minutes 源偏好，旧 legacy 基线归档在 `eval/results/baselines/pre_hybrid_only/`，更早的 claim 口径基线归档在 `eval/results/baselines/pre_claim_metric/`。人工 faithfulness audit 仍未复核（RAG 0/30，Agent 0/30）；已用最终 v7 结果重新生成 30 条 RAG 与 30 条 Agent 的待审 packet（`eval/results/rag_human_review_packet.md` / `agent_human_review_packet.md`），packet 内附带 AI 预审建议（单独字段，不记为 human label；RAG 30/30 有建议、Agent 19/30 有建议），但人工标签必须由独立 reviewer 填写，因此 Unsupported Claim Rate 仍是规则/词法自动代理。`agent_eval_mock_hybrid_only.json` 只是确定性 harness 自测，不应当当作模型能力成绩。

LLM-as-judge 复核：使用独立 MiniMax `MiniMax-M2.7`（`https://api.minimaxi.com/v1`）完成 60/60 条判定。补齐 Agent 审计证据后，RAG 为 22 supported / 8 qualified / 0 unsupported，Agent 为 17 supported / 12 qualified / 1 unsupported；与 `assistant_pre_review` 的一致率为 RAG 56.67%、Agent 57.89%（19 条可比），对应 Cohen's kappa 为 0.1096 / 0.0130，说明预审建议只能作为弱校准信号，不能替代人工金标。结果写入 `eval/results/llm_judge_review.json`，与 `human_label` / `review_status` 分开保存。

在移除旧切换开关之前，同一 release、同一模型/prompt 的 legacy PydanticAI 路径与 LangGraph 混合编排做过一轮 v6 历史 A/B：Agent 40/40 通过不变，unnecessary tool call 5.95% → 2.38%，wasted 11.51% → 9.13%，请求/token 114/255,366 → 97/227,205，但 P95 延迟 3.60s → 4.26s，claim citation precision 0.872 → 0.846；完整 79 条套件由 legacy 的 78/79（一次超时）变为 79/79，12×3 core 全通过 12/12。legacy 模式现已移除，当前只有混合编排路径。完整结果见 `eval/README.md` 的 Hybrid LangGraph A/B 小节。

指标口径说明（2026-12-25）：`claim_citation_precision` / `claim_citation_recall` 按每个声明及其 `acceptable_sources` 判定；额外声明和挂到金标声明上的非金标来源都不会仅因不在整题来源集合中而被判错，而是按该来源是否支持对应声明判定。工具指标拆分为 `unnecessary_tool_call_rate`（不在 required/optional 集合中的调用）、`redundant_tool_call_rate`（同一工具超过次数上限）和 `wasted_tool_call_rate`（两者合计），并允许 `optional_tools` / `accepted_tool_traces` 标注合理前置步骤。策略拦截或预算停止的调用单独记为 `policy_blocked_tool_call_rate`，不计入 tool error。逐题 trace 可用 `python -m eval.trace_report <result.json>` 生成。

评测细节、数据集口径、成本控制和复现命令见 [`eval/README.md`](eval/README.md)；面试与架构总览见 [`agent.md`](agent.md)，目录导航见 [`docs/architecture.md`](docs/architecture.md)，优化方案见 [`docs/evaluation-plan.md`](docs/evaluation-plan.md)。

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
