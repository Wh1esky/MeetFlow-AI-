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
  └─ Assistant 问答 → Intent → Skill/Policy → bounded Plan → PydanticAI Agent
                                      ├─ MCP capability boundary → read tools / resources
                                      ├─ RAG → evidence refs → citation/claim checks
                                      ├─ working memory → 当前请求内的状态
                                      ├─ long-term memory → 用户/项目隔离的显式记忆
                                      └─ proposal tools → Pending Proposal → 用户确认 → 状态变更
```

## Agent 控制架构

Agent 不是直接连接数据库的通用聊天机器人，而是一个受约束的执行器：

1. `intent_schema.py` 先做确定性的意图识别，得到领域、动作、风险和是否需要审批。
2. `skills.py` 把意图映射到有限技能；`policy.py` 再生成本次请求的工具白名单、禁用工具和调用上限。
3. `planning.py` 生成可审计的最小计划。计划只描述步骤，不在规划阶段执行工具；提案类计划先收集证据，再生成待审批 proposal。
4. `mcp_boundary.py` 注册 MCP 风格的 server/tool/resource 能力清单。当前使用 `local-adapter`，它是协议适配边界，不宣称已经连接远程 MCP 服务；未来接入 stdio 或 Streamable HTTP 时仍复用同一份 Policy/Approval 校验。
5. `memory_layers.py` 区分请求级 working memory 和显式持久记忆；长期记忆能力只在用户明确请求记忆时暴露，避免普通问答产生冗余调用。
6. `evidence.py` 对回答声明做来源覆盖检查，并裁剪明确无关的引用标记；无法判定时保留原引用，优先保证召回。
7. 只有 proposal 经用户确认后才允许改变任务状态；删除、直接数据库写入等能力始终在 Agent 工具策略中禁用。

关键代码：`app/assistant/agent/{runtime.py,intent_schema.py,skills.py,policy.py,planning.py,mcp_boundary.py,memory_layers.py,evidence.py}`。

## 修改代码时的定位规则

- 页面行为从 `app/*/routes.py` 开始查；数据写入优先查对应的 service/domain 模块，而不是在模板中补逻辑。
- 会议处理流程查 `app/tasks/process.py` 和 `app/providers/`；Project Assistant 查 `app/assistant/routes.py` 与 `app/assistant/agent/`。
- Agent 新增只读能力放在 `agent/tools.py`；需要改变项目状态时只能增加 proposal 流程，不能让模型直接调用数据库写入函数。
- RAG 的文本抽取、索引和召回分别查 `text_extract.py`、`indexing.py`、`retrieval.py`；重排和 embedding 是可选实验能力。
- 新功能测试放在 `tests/`，评测口径和固定数据放在 `eval/`，不要把一次运行产生的 JSON 结果提交到 `eval/results/`。

## 公开仓库边界

源码包可以包含代码、测试、文档和 `eval/data/` 中的公开 fixture；不得包含 `.env`、真实会议资料、上传文件、数据库、日志、模型缓存、评测生成结果或真实 API 凭据。根目录和 `eval/` 下看起来杂乱的本地目录如果被 Git 忽略，不代表它们是项目源码的一部分。
