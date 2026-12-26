# MeetFlow AI 项目架构导航

本文档用于说明仓库中各目录的职责，帮助贡献者快速定位代码。根目录只保留启动入口、部署文件和 Python/Node 依赖声明；运行产生的数据库、上传文件、日志和评测结果不属于源码包。

## 目录总览

```text
.
├── app/                    应用源码
│   ├── auth/               登录、账户与用户边界
│   ├── dashboard/          首页与项目概览
│   ├── meetings/           会议上传、列表与详情
│   ├── templates/actions/  行动项和项目任务页面模板
│   ├── assistant/          Project Assistant、RAG、Agent、记忆和提案
│   ├── admin/              管理员页面和 provider 配置
│   ├── api/                健康检查、指标和 HTTP API
│   ├── providers/          语音与 LLM provider 适配层
│   ├── tasks/              Celery 异步任务
│   ├── templates/          Jinja 页面模板
│   ├── static/             CSS、JavaScript 和静态资源
│   ├── utils/              音频、文本和存储工具
│   ├── models.py           会议、用户等基础数据模型
│   ├── action_center.py    项目、任务、候选行动项和会议关联
│   ├── change_center.py    任务变更集与确认逻辑
│   └── scheduling.py       排期和工作日规则
├── eval/                   评测代码与可公开 fixture
│   ├── data/               固定数据集、gold evidence 和 holdout
│   ├── *.py                RAG、Agent、安全、judge 和 release gate
│   ├── results/            本地生成结果，已被 Git 忽略
│   └── official_*/         官方 benchmark 运行产物，已被 Git 忽略
├── tests/                  应用、Agent、RAG 和评测 harness 测试
├── tools/                  辅助工具，不参与 Web 主流程
├── docs/                   配置、运维、provider 和架构文档
├── assets/                 README 展示图片
├── run.py                  Flask 开发入口
├── celery_worker.py        Celery worker 入口
├── Dockerfile              Web 镜像构建
├── docker-compose.yml      Web、worker 和 Redis 编排
└── requirements*.txt       依赖分层
```

## 请求与数据流

```text
浏览器/API
  ├─ 会议上传 → Celery → Speech Provider → Transcript
  │                              └──────→ LLM minutes/action items
  │                                           └────→ ActionCandidate
  │                                                   └────→ 用户确认 → ProjectTask
  └─ Assistant 请求 → Orchestrator
                         ├─ 普通问答/查询 → Intent → Skill/Policy → bounded Plan → PydanticAI Agent
                         │                    ├─ MCP capability boundary → read tools / resources
                         │                    ├─ RAG → evidence refs → citation/claim checks
                         │                    ├─ working memory → 当前请求内的状态
                         │                    └─ long-term memory → 用户/项目隔离的显式记忆
                         └─ task/meeting proposal → LangGraph workflow
                                                      └─ Pending Proposal → 用户确认 → 状态变更
```

## Agent 控制架构

Agent 不是直接连接数据库的通用聊天机器人，而是一个受约束的执行器：

1. `intent_schema.py` 先做确定性的意图识别，得到领域、动作、风险和是否需要审批。
2. `skills.py` 把意图映射到有限技能；`policy.py` 再生成本次请求的工具白名单、禁用工具和调用上限。
3. `planning.py` 生成可审计的最小计划。计划只描述步骤，不在规划阶段执行工具；任务/会议提案的流程由 LangGraph 的 `workflow/runner.py` 单独生成。
4. `mcp_boundary.py` 注册 MCP 风格的 server/tool/resource 能力清单；`app/assistant/mcp_server.py` 提供只读 stdio JSON-RPC server，复用同一份 Policy/Approval 校验，不暴露写工具、memory write 或数据库工具。
5. `memory_layers.py` 区分请求级 working memory 和显式持久记忆；长期记忆能力只在用户明确请求记忆时暴露，避免普通问答产生冗余调用。
6. 带明确任务 ID 的排期 what-if 直接调用 `dry_run_schedule`；普通问答的证据检索受技能上限约束。会议问题若明确提到 transcript/minutes，或问题同时包含已关联会议标题和 mentioned/said/discussed 等 speech 词，runtime 会设置 preferred meeting source，`search_project_knowledge` 也只返回对应来源，避免 transcript/minutes 混用。
7. 显式新增记忆请求直接走 `write_memory`；只有回忆、修改、合并或遗忘既有记忆时才启用 `search_memory` / `read_memory`。
8. `evidence.py` 对回答声明做来源覆盖检查，并裁剪明确无关的引用标记；无法判定时保留原引用，优先保证召回。
9. 只有 proposal 经用户确认后才允许改变任务状态；删除、直接数据库写入等能力始终在 Agent 工具策略中禁用。

关键代码：`app/assistant/orchestrator.py` 是统一入口；PydanticAI runtime 在 `app/assistant/agent/{runtime.py,intent_schema.py,skills.py,policy.py,planning.py,mcp_boundary.py,memory_layers.py,evidence.py}`。

工程增强：`agent/context.py`（滚动摘要）、`agent/retry.py`（工具重试/退避）、`agent/memory_extraction.py`（待审批记忆候选）、`cancellation.py`（协作式取消）、`background.py`（后台抽取）、`capacity.py`（单进程并发限流）。方案与边界见根目录 `agent.md`。

PydanticAI runtime 的模型工具面只包含只读项目和记忆工具，不再注册 `propose_*` 写工具；proposal 写操作完全由 `app/assistant/workflow/` 的确定性节点拥有。

### LangGraph 混合编排

`task_proposal` / `meeting_proposal` 两类高风险流程会从 `app/assistant/orchestrator.py` 分流到 `app/assistant/workflow/`；其余问答仍由 `app/assistant/agent/runtime.py` 的 PydanticAI runtime 处理：

```text
app/assistant/
├── routes.py          Flask 路由与持久化
├── orchestrator.py    唯一 turn 入口，按 intent 路由
├── agent/             PydanticAI runtime、工具、policy、memory、evidence
└── workflow/          LangGraph 状态图、节点、状态、结果转换
```

```text
classify_intent → extract_slots → load_target → retrieve_evidence
→ validate_evidence → draft_proposal → create_pending_proposal → return_pending
```

缺字段、目标不可用、证据不足分别进入 `return_clarification`，异常进入 `return_error`。PydanticAI 只在 `extract_slots` 中缺少确定性字段时做结构化抽取；节点不向模型暴露 `propose_*` 写工具，pending proposal 由确定性节点调用 `normalise_proposals` 创建，并按 request_id + payload fingerprint 做应用层幂等；数据库对 pending proposal 的 `(project_id, kind, fingerprint)` 有部分唯一索引，冲突时回查已有 proposal。`get_meeting_candidate` 仍是 meeting link 的前置校验，审批后的 `apply_proposal` 继续由现有 Accept 路由执行。只读节点对 transient failure 最多重试两次并退避，可选证据检索失败会降级继续；`workflow`（planned/actual nodes、node_history、outcome、retries）会写入结果并持久化到 `AssistantMessage.workflow_json`，供 trace 与评测使用；普通只读 runtime 也会写入 `pydanticai_read_only` 的 workflow trace。

## 修改代码时的定位规则

- 页面行为从 `app/*/routes.py` 开始查；数据写入优先查对应的 service/domain 模块，而不是在模板中补逻辑。
- 会议处理流程查 `app/tasks/process.py` 和 `app/providers/`；Project Assistant 查 `app/assistant/routes.py` 与 `app/assistant/agent/`。
- Agent 新增只读能力放在 `agent/tools.py`；需要改变项目状态时只能增加 proposal 流程，不能让模型直接调用数据库写入函数。
- RAG 的文本抽取、索引和召回分别查 `text_extract.py`、`indexing.py`、`retrieval.py`；重排和 embedding 是可选实验能力。
- 新功能测试放在 `tests/`，评测口径和固定数据放在 `eval/`，不要把一次运行产生的 JSON 结果提交到 `eval/results/`。

## 公开仓库边界

源码包可以包含代码、测试、文档和 `eval/data/` 中的公开 fixture；不得包含 `.env`、真实会议资料、上传文件、数据库、日志、模型缓存、评测生成结果或真实 API 凭据。根目录和 `eval/` 下看起来杂乱的本地目录如果被 Git 忽略，不代表它们是项目源码的一部分。
