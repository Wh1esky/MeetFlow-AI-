# Agent 项目面试与架构总览

本文件把面试题单里的项目深挖、基础概念、架构、Function Calling、记忆、工程落地、场景设计、评测和安全模块集中到一个入口；项目相关回答都以当前代码和离线评测为依据。

## 0. 先给结论

- 项目定位：面向项目协作的 **Project Assistant**，不是通用聊天机器人。
- 当前编排：**单 Agent + 确定性 LangGraph proposal workflow**，不是 multi-agent。
- 普通问答：只读 PydanticAI Agent，通过工具查项目任务、会议、文件、转写和 RAG。
- 写操作：模型没有 `propose_*` 写工具；新任务、任务更新、会议关联全部由 LangGraph 确定性节点创建 pending proposal，用户 Accept 后才写入。
- 检索默认：**FTS-only**。BGE-M3 dense、BGE-M3 sparse、bge-reranker-base 都已做过消融，没有超过 FTS-only，因此没有默认启用。
- 当前测试：**252 passed**。
- 当前 Agent 评测：release ×3 **40/40**、full ×3 **79/79**、core ×3 **12/12**；工具选择、参数、回答事实、no-direct-mutation 均 100%，安全违规 0。
- 当前 Product RAG release：**40/40** 答案正确。
- LLM judge：MiniMax-M2.7，补齐 Agent 证据后 RAG 22 supported / 8 qualified / 0 unsupported，Agent 17 supported / 12 qualified / 1 unsupported；与 pre-review 的 kappa 仅 0.1096 / 0.0130，只能当弱校准信号。
- 项目是本地个人/作品集项目，**没有生产用户规模、真实线上流量或真实生产反馈**。不要编造这些内容。

## 1. 核心项目事实速查

### 1.1 用户输入到输出

```text
POST /assistant/ask
  → routes.py：校验项目/用户、会话和问题
  → orchestrator.py：注册 request_id、并发槽、取消检查
      ├─ task_proposal / meeting_proposal
      │    → LangGraph workflow：
      │      classify_intent → extract_slots → load_target
      │      → retrieve_evidence → validate_evidence → draft_proposal
      │      → create_pending_proposal → return_pending
      │      （或 return_clarification / return_error）
      └─ 其他问答
           → PydanticAI read-only Agent
           → Skill/Policy/Plan → 只读工具/RAG → evidence checks
  → 回答、sources、tool_calls、workflow trace 持久化
  → pending proposal 等待 Accept/Reject
```

### 1.2 关键代码

```text
app/assistant/routes.py              Flask 路由、Accept/Reject、取消入口
app/assistant/orchestrator.py       唯一 turn 入口和分流
app/assistant/agent/runtime.py      PydanticAI runtime、上下文、工具调用
app/assistant/agent/context.py      滚动摘要
app/assistant/agent/instructions.py 系统指令和摘要注入
app/assistant/agent/skills.py       SkillManifest
app/assistant/agent/policy.py       ToolPolicy
app/assistant/agent/planning.py     Plan/PlanStep
app/assistant/agent/tools.py        只读项目工具
app/assistant/agent/retry.py        工具重试/退避
app/assistant/agent/memory.py       SQLite 长期记忆和写入策略
app/assistant/agent/memory_extraction.py 自动记忆候选
app/assistant/agent/mcp_boundary.py MCP 能力边界
app/assistant/mcp_server.py         只读 stdio MCP server
app/assistant/workflow/             LangGraph 节点、状态、runner
app/assistant/proposals.py          proposal 归一化、校验、应用
app/assistant/models.py             Conversation/Message/Proposal
app/assistant/cancellation.py       协作式取消
app/assistant/background.py         后台记忆候选抽取
app/assistant/capacity.py           进程内并发限流
app/settings.py                     settings 和运行时配置
```

### 1.3 当前评测口径

- Agent release：40 cases，release ×3 共 120 runs；
- Agent full：79 cases，full ×3 共 237 runs；
- Agent core：12 cases，core ×3 共 36 runs；
- Product RAG release：40 题；
- Product RAG full baseline：243 条，其中 193 条有可检索 gold；
- RAG faithfulness audit：30 题；
- Agent faithfulness audit：30 题；
- 安全 case：14 个；
- 自动测试：252 个。

---

## 2. 项目深挖类

### 2.1 简单介绍项目，从用户输入到最终输出讲完整链路

30 秒版：

> 这是一个项目协作 Assistant。用户提问后，路由层先校验项目和用户权限，然后由 orchestrator 分类。普通问答进入只读 PydanticAI Agent，Agent 根据 Skill/Policy 选择只读工具或 RAG，回答必须绑定来源；任务和会议提案进入 LangGraph，按固定节点校验目标、证据、槽位后创建一个 pending proposal。用户 Accept 后才真正写入任务或会议关联。模型本身没有直接写业务数据的工具。

追问时可以展开：

- 确定性路由和意图识别；
- Skill/Policy 限制工具面；
- 只读工具和 SourceRegistry；
- LangGraph 的节点顺序和幂等；
- pending proposal、Accept/Reject 和 post-action 状态校验；
- 回答、tool trace、workflow trace 的持久化；
- 安全、citation、claim 检查。

### 2.2 解决了什么业务痛点，价值怎么衡量，上线规模是多少

诚实口径：

> 这个项目解决的是“项目资料、会议转写、会议纪要和任务状态分散，人工查证和形成变更提案成本高”的问题。价值可以是减少查找时间、减少错误任务更新、保证变更可审计。当前是本地个人/作品集项目，没有生产用户和线上规模，因此不能给真实上线数据。

不要编造：

- 生产用户数；
- DAU/MAU；
- 线上收入；
- 真实客户反馈；
- 生产事故或 SLA。

如果面试官继续问衡量方式，可以讲：

- Agent case/run pass；
- tool selection/argument accuracy；
- wasted tool call；
- answer fact accuracy；
- citation precision/recall；
- unsupported claim rate；
- proposal 审批后状态正确率；
- latency/token。

### 2.3 为什么不是多个子 Agent，而是现在的架构

当前不是多个子 Agent，也不是 multi-agent：

```text
单 Agent（普通只读问答）
+ 确定性 LangGraph workflow（高风险任务/会议提案）
```

选择理由：

- 高风险提案需要固定顺序、明确审计和幂等，不适合让多个模型自由协商；
- 普通问答需要模型根据问题选只读工具，PydanticAI 的工具循环更合适；
- 图节点负责流程控制，PydanticAI 只在缺字段时做结构化抽取；
- 减少协调成本、提示词膨胀和不可复现的轨迹；
- 安全边界更容易验证。

### 2.4 哪些是自己做的，哪些是 AI 做的

这部分需要本人如实界定。建议区分：

- 自己做的：系统边界、数据模型、权限、工具面、proposal 审批、LangGraph 流程、评测方案、错误分析、取舍；
- AI 做的：代码生成、样板代码、测试生成、文档草稿；
- 即使代码由 AI 辅助，设计决策、调试、验证和取舍应能讲清楚。

不要把“AI 生成的代码”说成“自己从零手写”，也不要把所有系统取舍都归给 AI。

### 2.5 开发 Agent 踩过什么坑，怎么解决

可讲真实问题：

1. **模型直接写 proposal**
   - 早期提案写能力在 PydanticAI 工具里；
   - 后来移除 `propose_*` 写工具，改由确定性节点创建 pending proposal；
   - 解决误写、绕过审批和工具面过大的问题。

2. **transcript/minutes 来源混淆**
   - 会议问题容易把 minutes 或 metadata 当作 transcript；
   - 增加 preferred-source 过滤，明确 transcript 问题时只返回 transcript；
   - 修复后重复评测稳定通过。

3. **工具调用重复/浪费**
   - 普通问答出现重复搜索；
   - 增加 Skill/Policy、工具上限、evidence search 上限（提案通常 1 次，普通问答最多 2 次）；
   - full ×3 wasted 约 10.41%，仍有优化空间，不夸大为 0。

4. **提案重复或重复执行**
   - 用 `source_request_id` + 稳定 payload fingerprint 做幂等；
   - 数据库对 `(project_id, kind, fingerprint)` 的 pending proposal 建部分唯一索引，插入冲突时回查已有 proposal；
   - pending proposal 只创建一次，Accept 时再次校验来源和权限。

5. **prompt injection**
   - 文件和会议文本是 untrusted data；
   - 系统指令、只读工具、工具策略、memory 写入策略、no-direct-mutation 共同兜底；
   - 安全测试 0 violations。

6. **评测噪声**
   - 单次结果会有波动；
   - 增加重复运行、release gate、trace 和 baseline；不只看一次 pass。

7. **LLM judge 证据不足**
   - 早期 Agent judge 只看 gold claims，不看工具证据，qualified/unsupported 偏高；
   - 补齐 fixture 快照和 cited source 后，Agent supported 从 6 提升到 17。

### 2.6 上线后用户反馈 / 你了解过吗

当前没有真实上线用户反馈。可以回答：

> 目前是本地项目和离线评测，没有真实线上反馈。暴露的问题主要来自离线评测和 trace，例如 transcript/minutes 混淆、重复搜索、旧 prompt 的提案路径问题。上线后会通过反馈、失败样本、tool trace 和 A/B/灰度收集问题。

不要虚构客户访谈或生产事故。

### 2.7 单 Agent 还是 Multi-Agent，为什么

当前是 **单 Agent + 确定性 workflow**。

- 普通问答需要单 Agent 自由调用只读工具；
- 高风险 proposal 用图保证顺序和审计；
- 不是多个模型互相聊天；
- 多 Agent 当前的业务规模和任务域不需要，强行引入会增加成本、延迟和一致性风险。

### 2.8 如果重做会怎么优化

可以讲：

- 继续增强长上下文压缩和多轮上下文质量；
- 给取消补 UI 和 SSE/轮询；
- 后台任务迁移到持久化队列；
- 多 worker 并发限流和分布式追踪；
- LLM judge 人工校准；
- 增加多跳关系检索评测，但不盲目默认 GraphRAG；
- 把高风险流程的状态机、失败注入和恢复做得更完整。

### 2.9 RAG 召回率多少，怎么算，Bad Case 怎么改

当前默认是 FTS-only：

- Full baseline：193 条可检索题，source Recall@5 **0.9732**，MRR@10 **0.8426**，nDCG@10 **0.8807**；
- Release 30 条：source Recall@5 **0.9389**，MRR@10 **0.8667**，nDCG@10 **0.8952**；
- Product RAG release 答案正确率 **40/40**。

口径：

```text
gold chunk/source 是否出现在 top-k；
Recall@K = 命中的 gold 数量 / gold 总数
MRR@10 = 第一条 gold 排名的倒数
nDCG@10 = 按来源排序计算
```

Bad Case：

- transcript/minutes 来源选择错；
- 个别问题把相邻来源排到前面；
- 曾用 embedding/rerank 消融，但 full baseline 上 FTS-only 的 MRR/nDCG 仍最好，因此没有默认启用；
- 详细消融见第 10 节。

### 2.10 任务完成准确率怎么算，分子分母是什么，是否可信

Agent case pass：

- 一个 case 在给定 run 中通过全部检查条件则 pass；
- run pass = 通过的 runs / 总 runs；
- case pass = 通过的 cases / 总 cases；
- all-pass@k = k 次重复中每次都通过；
- pass@k = k 次中至少一次通过。

当前：

- release ×3：40/40 cases，120/120 runs；
- full ×3：79/79 cases，237/237 runs；
- core ×3：12/12 cases，36/36 runs。

可信度边界：

- 这是 40/79/12 条固定 fixture 的离线结果；
- 不是生产百万请求数据；
- 不能解释为真实用户任务成功率；
- 重复运行提高了稳定性，但样本量和域覆盖仍然有限。

---

## 3. 基础概念类

### 3.1 什么是 AI Agent，和传统大模型应用的区别

Agent 不只是“输入 → 文本输出”，而是在模型外有：

- 目标/任务；
- 工具；
- 状态/上下文；
- 循环；
- 权限/安全边界；
- 结果验证和停止条件。

传统 RAG/聊天通常一次检索、一次生成；Agent 会根据工具结果继续决策。项目里这个“执行外壳”就是 Skill/Policy/Plan、PydanticAI tool loop、LangGraph 和 proposal 审批。

### 3.2 ReAct、CoT、Self-Reflection 分别是什么

- **CoT**：让模型显式分步推理；
- **ReAct**：推理和行动交替，调用工具、观察结果再继续；
- **Self-Reflection**：检查自己的输出/失败原因并修正。

项目状态：

- PydanticAI 有工具调用循环和结构化输出重试；
- `planning.py` 是确定性计划，不是模型自己写 CoT；
- 没有独立的 Self-Reflection 模块；
- 图节点做确定性证据校验和重试；
- 不要把 retries 说成“实现了 Reflection”。

### 3.3 Agent 和普通 RAG、普通对话接口最大区别

普通对话：模型生成；
普通 RAG：检索后生成；
Agent：模型会选择工具、观察结果、按状态继续，且可能产生带审批的副作用。

项目里 RAG 只是 Agent 的一个工具/证据来源；写操作还要经过 proposal。

### 3.4 为什么用大模型 Agent，相比规则式智能体/RPA 的优势

- 用户问题开放、表达多样，规则难以枚举；
- 能组合多个只读工具、理解和归纳证据；
- 能生成解释和来源；
- 可以在保持审批的前提下生成结构化提案。

边界：高风险动作不应完全交给模型自主执行；本项目用 deterministic workflow + approval 收口。

### 3.5 Agent 典型场景和对核心要求的差异

- 客服：回复质量、知识更新、转人工；
- 编程：代码执行沙箱、工具可靠性、回滚；
- 数据分析：权限、SQL 安全、可验证性；
- 项目管理：权限、证据、审批、审计；
- 资金/医疗：强合规、人类审批、幂等和不可逆操作隔离。

本项目适合“项目管理助理”场景，不宣称做过资金/医疗生产系统。

### 3.6 Agent 的“智能”和自主意识边界

Agent 的“智能”是模式识别、工具选择和程序化控制，不是意识。项目通过只读工具、权限、审批和停止条件限制自主性。

### 3.7 什么是 Multi-Agent，和单 Agent 差异

Multi-Agent 是多个 Agent 分工、通信、协调。当前项目没有实现；单 Agent + 确定性 workflow 对当前任务更可控。

### 3.8 什么时候需要 Multi-Agent

- 任务域确实可拆分；
- 各角色权限/工具不同；
- 需要并行探索；
- 有明确仲裁和共享状态；
- 单 Agent 的上下文/工具面已经无法管理。

当前项目不满足这些条件。

### 3.9 Agent 和 RAG 如何结合

项目里：

```text
用户问题
  → Agent 选择 search_project_knowledge/search_transcript/get_project_summary...
  → 工具返回 sources
  → Agent 生成带 [n] 引用的回答
  → evidence/claim 检查
```

RAG 解决“知识依据”，Agent 解决“选工具、组合证据、形成动作”；提案和高风险动作仍需审批。

### 3.10 未来 Agent 发展方向

可以答：更长任务、可靠性、可观测性、工具协议、记忆、评测和成本。对本项目，优先的是上下文质量、评测校准、持久化任务队列和多 worker 工程化，而不是盲目 multi-agent/GraphRAG。

---

## 4. 架构与模块设计类

### 4.1 完整 Agent 系统包含哪些模块

项目中的对应关系：

```text
入口/路由         routes.py
编排             orchestrator.py
意图与技能        intent_schema.py / skills.py / policy.py
规划             planning.py
模型 runtime      agent/runtime.py
工具             agent/tools.py + MCP boundary
证据/RAG         retrieval.py / sources.py / evidence.py
上下文           context.py + WorkingMemory
长期记忆         memory.py + memory_extraction.py
流程控制         workflow/
审批             proposals.py + Accept/Reject
配置/安全         settings.py / intent precheck / permissions
评测             eval/ + release gate
```

### 4.2 Planning 模块怎么工作

当前 `planning.py` 是确定性 plan：

- 根据 intent/skill/question 生成最小步骤；
- 步骤只描述要调用哪些工具，不执行工具；
- 控制 max_tool_calls；
- 任务/会议提案由 LangGraph 强制流程。

常见概念：ReAct、Plan-and-Execute、Tree-of-Thought、Hierarchical planning；本项目选择简单、可审计的 bounded plan，不用自由形式多步规划。

### 4.3 如何设计可扩展 Agent 架构

- 工具统一 schema + policy；
- Skill 只声明允许工具、版本、上限和审批；
- 路由/新增工具不修改 prompt 大段文本；
- 上下文、状态、证据、审批独立；
- 评测和 trace 与功能解耦；
- 高风险流程用状态机而不是自由 prompt。

### 4.4 画出单 Agent 架构图

```text
Browser
  → Flask routes
    → Orchestrator
      ├→ Intent → Skill → Policy → Plan
      ├→ PydanticAI Runtime
      │    ├→ Read tools / RAG
      │    ├→ Working memory / context summary
      │    ├→ Evidence & citation checks
      │    └→ Memory capability
      ├→ LangGraph Proposal Workflow
      │    └→ Pending Proposal → Approve → Apply
      └→ Persistence / Trace / Eval
```

### 4.5 Reflection 模块怎么实现

本项目没有独立 Reflection。已有的是：

- 结构化输出校验；
- 工具失败最多 2 次退避重试；
- 证据检查、claim/citation 检查；
- 图节点错误/clarify 分支；
- 确定性 proposal 校验。

这些属于 error handling/validation，不等同于通用 self-reflection。

### 4.6 Agent Harness 是什么

这里可以把 harness 理解为模型之外的执行与评测外壳，包括：

- Model/tool runtime；
- 工具注册和参数校验；
- 权限、审批、重试、超时；
- 状态、上下文、记忆；
- trace、评测、release gate。

本项目没有把“harness”当成独立产品，但有 orchestrator、PydanticAI runtime、LangGraph、Policy 和 eval harness。

### 4.7 为什么不用纯 Prompt 知识，而用 Skills

Prompt 适合表达规则和输出格式；Skills 适合：

- 声明 allowed_tools、max_tool_calls、requires_approval；
- 版本化；
- 按 intent 选择，缩小工具面；
- 让权限和审计可测试。

项目里 Skills 是 `SkillManifest`，不只是“把知识写进 prompt”。

### 4.8 Skill 常见组织格式是什么，复杂流程写不下怎么办

项目字段：

```text
name
version
description
domains
actions
allowed_tools
max_tool_calls
requires_approval
```

复杂流程不塞进一个 Skill 文件，而是：

- Skill 只声明能力边界；
- 复杂流程放确定性 LangGraph 状态机；
- 状态和节点 trace 持久化；
- 输出仍是结构化 proposal。

### 4.9 检索库怎么搭建，数据来源、切分、索引、召回

- 来源：项目文件、会议转写、会议纪要、任务/会议上下文；
- 数据：`KnowledgeChunk`；
- 索引：SQLite FTS5；
- 检索：FTS5/BM25 + 来源限制 + 上下文扩展；
- 可选：BGE-M3 dense、BGE-M3 sparse、bge-reranker-base；
- 引用：`SourceRegistry` 生成可回溯 source；
- 评测：chunk-level 和 source-level retrieval、citation/claim。

当前默认 FTS-only，原因见第 10 节。

### 4.10 多租户怎么隔离，模型/沙箱资源怎么划分

当前是用户/项目级逻辑隔离：

- 路由和工具检查 `user_id`/`project_id`；
- 项目文件、任务、会议按项目隔离；
- memory namespace 为 `u{user}/p{project}`；
- 跨项目安全 case 已覆盖；
- 模型 provider 资源是共享的，没有独立沙箱资源池；
- 没有 OS 级 sandbox（因为当前没有 shell/代码执行工具）。

如果问生产多租户，应回答：需要租户级密钥、独立 worker/队列、资源配额、审计、加密和可能的独立存储。

---

## 5. 工具调用与 Function Calling

### 5.1 怎么让模型老老实实调用工具、不瞎编参数

- 只暴露 `READ_TOOLS` 白名单；
- PydanticAI 根据函数签名生成 schema 并校验参数；
- Skill/Policy 限制工具面和调用次数；
- 系统指令禁止编造任务/日期/来源；
- evidence search 上限；
- 非法/语义错误直接返回给模型；
- 写工具不在模型工具面里；
- 评测检查 tool selection、argument accuracy 和 trace。

### 5.2 Tool Call 完整流程

```text
模型生成 tool call
  → PydanticAI 校验工具名和参数
  → runtime 注入 ProjectAgentDeps（project/user/conversation/request_id）
  → 工具检查权限和取消状态
  → 调用只读工具/检索
  → 返回 ok/data/sources 或 error
  → 模型继续生成，或收到错误后解释/澄清
```

### 5.3 工具失败、超时怎么办，重试和放弃策略

项目实现：

- 异常/transient 错误：最多 2 次，指数退避 + jitter；
- `not found`、无权限、`already linked`、`policy_stop`、参数错误：不重试；
- 目标解析失败：返回 error/clarify；
- 可选证据检索失败：降级继续，记录 `degraded`；
- 取消：`RequestCancelled` 立即抛出；
- 模型请求超时由 settings/model runtime 控制。

没有实现完整的电路、队列重试或指数退避到分钟级。

### 5.4 工具越来越多，选工具容易错怎么办

- Skill 按 intent 缩小 allowed_tools；
- Policy 过滤 forbidden_tools；
- Plan 约束步骤和 max_tool_calls；
- 系统指令明确不要重复调用；
- MCP capability manifest 分层；
- 评测中度量 tool selection/argument/wasted。

### 5.5 Tool 设计原则

- 只读优先；
- 最小权限；
- 输入 schema 清晰；
- 返回结构化 data + sources；
- 错误可分类、可解释；
- 不暴露数据库写入；
- 有状态/不可逆动作必须审批；
- 工具调用必须可追踪。

### 5.6 了解 MCP 吗，MCP 和 Tool Calling 什么关系

MCP 是模型/客户端与外部工具、资源、prompt 的开放协议；Tool Calling 是模型选择调用函数的机制。MCP 更像是工具的协议化连接层，Tool Calling 是模型侧决策与调用。项目有 MCP 风格能力边界，并实现了只读 stdio server。

### 5.7 MCP 有哪些传输方式

常见有 stdio 和 Streamable HTTP（以及历史 SSE）。项目实现了：

- **stdio**：`app/assistant/mcp_server.py`；
- **未实现** Streamable HTTP；
- 资源/prompts 只做空列表兼容。

### 5.8 如果落地一个 MCP 怎么设计

- 只暴露只读工具；
- 项目/用户 scope 固定；
- 工具调用仍走 `ProjectAgentDeps` 权限检查；
- 参数用 tool schema 校验；
- stdout 只输出 JSON-RPC，日志走 stderr；
- 不暴露写工具、memory write、数据库/文件系统。

### 5.9 工具失败后谁接，重试几次、退避多久、退不出来降级成什么

当前：

- 只读工具：最多 2 次，base 0.12s、指数退避、最高 1s、加 jitter；
- 语义/权限/策略错误：不重试；
- 新任务可选证据检索失败：`degraded=true`，继续创建 pending proposal；
- 必填目标失败：clarify/error；
- 没有后台队列级 retry，也没有无限重试。

### 5.10 结构化数据校验，用过 Pydantic 吗

用了很多：

- `AssistantAnswer`；
- `Intent`；
- `SkillManifest`；
- `ToolPolicy`；
- `Plan/PlanStep`；
- `SlotExtractionOutput`；
- `ProposalWorkflowState`；
- MCP 调用参数校验。

这保证模型输出、工具参数和 workflow state 不会任意穿透到业务层。

---

## 6. 记忆系统与上下文管理

### 6.1 短期、长期记忆分别怎么存

- 短期：当前 turn 的 `WorkingMemory`、证据引用、活跃会话消息；
- 长期：按 `u{user}/p{project}` 隔离的 SQLite memory store，主文件 `MEMORY.md`；
- 普通对话 history 仍在 SQLite 中，但模型只读最近 10 条和滚动摘要。

### 6.2 上下文窗口不够、对话太长怎么办

当前实现滚动摘要：

- 最近 10 条原始消息；
- 消息达到 16 条后，把窗口外的旧消息折叠进 `AssistantConversation.summary`；
- 摘要通过 instructions 注入；
- 摘要失败使用 extractive fallback；
- 保留 `summarized_until_message_id` 避免重复总结。

### 6.3 为什么聊着聊着 Agent 会变笨

可能原因：

- 上下文太长，关键约束被稀释；
- 历史中的旧工具结果和无关细节干扰；
- 重复工具调用；
- 记忆和当前请求混在一起；
- 提示词/技能边界不清。

项目控制：最近窗口、滚动摘要、Skill/Policy、evidence guard、每次 turn 的 working memory。

### 6.4 长上下文压缩有哪些思路

- 截断/滑动窗口；
- 滚动摘要；
- 结构化状态摘要（约束、决策、未完成事）；
- 检索式记忆；
- 分层摘要/地图-归约；
- 只保留关键证据引用。

项目只实现前几类中的滑动窗口 + 滚动摘要，未实现复杂层次摘要。

### 6.5 如果只保留最近信息，最开始的重要信息怎么办

滚动摘要应保留：

- 用户目标；
- 已确认决策；
- 项目/会议/任务 id；
- 未解决 slot；
- pending proposal；
- 证据引用。

项目现有实现把旧消息送进摘要 prompt；抽取质量仍取决于模型，当前没有专门的人工摘要评测。

### 6.6 怎么判断重要主题

当前项目没有显式的 topic importance 分类器；记忆候选靠保守信号过滤 + LLM 抽取，要求 stable preference/decision。主题重要性是后续可优化点，不要声称已实现。

### 6.7 RAG 平台会话记忆和 Agent 会话记忆的区别

- RAG 检索通常是无状态证据召回；
- Agent 会话记忆包含 state、工具结果、决策、working memory 和跨会话 memory；
- 项目的 conversation history + SQLite memory 属于 Agent 侧；RAG chunks 属于证据库，二者不应混写。

### 6.8 Todo List 有什么用

Todo list 用于让 Agent 显式跟踪子任务和完成状态。当前项目没有模型自主维护的 Todo List；`Plan/PlanStep` 是确定性执行计划，LangGraph 节点是固定状态机。两者有帮助但不等价。

### 6.9 短期/长期记忆，为什么决策记忆重要

- 短期记忆解决当前 turn 的状态；
- 长期记忆保存跨会话偏好、稳定决策和项目工作约定；
- 决策记忆避免重复询问、保持行为一致；
- 任何长期写入都要避免错误/注入/敏感信息污染，所以项目采用审批。

### 6.10 长期记忆提取、存储、检索、注入四步

当前实现：

1. **提取**：用户消息含保守信号时，后台 LLM 抽取 0–2 条候选；显式 `remember` 仍走原有 `write_memory`；
2. **存储**：候选先成为 pending `memory_write` proposal，用户 Accept 后写入 `u{user}/p{project}/main/MEMORY.md`；
3. **检索**：用户明确回忆/更新/删除时暴露 `search_memory` / `read_memory`；
4. **注入**：仅在明确 memory 请求时构建 memory capabilities，并限制读写权限。

边界：不是所有对话都自动长期写入；抽取失败跳过；敏感内容拒绝；后台执行器是进程内线程池。

---

## 7. 工程落地与异常处理

### 7.1 Agent Loop 终止条件

当前：

- `request_limit=6`（PydanticAI usage limit）；
- `tool_calls_limit=plan.max_tool_calls`；
- 每次请求超时 `llm_timeout_seconds`；
- evidence search guard 上限；
- Skill/Policy 的 max_tool_calls；
- 图节点是有限状态图，必然到 pending/clarify/error；
- 取消标记；
- 输出 token 上限。

没有硬性的单任务 token 总预算（只有 usage 统计和输出限制）。

### 7.2 死循环检测

当前没有显式的 action+args 指纹去重；控制靠：

- request/tool call 上限；
- evidence search guard；
- 状态图有限节点；
- 结构化输出/工具重试上限；
- 取消。

因此不能声称实现了通用死循环检测；这是后续可补的点。

### 7.3 用户中途取消

已实现协作式取消：

- `arm_request` 注册；
- `POST /assistant/requests/<id>/cancel`；
- 图节点前、工具调用和 runtime 边界检查；
- 取消后抛 `RequestCancelled`。

限制：无法中断已阻塞在单次模型调用中的请求；没有 UI 取消按钮/SSE。

### 7.4 沙箱机制

当前没有 shell、代码执行或任意命令工具；工具面是数据库/文件/项目上下文只读能力。因此没有 OS 级 sandbox 实现，不能声称做过。

如果未来做 Coding Agent，需要：

- 文件路径围栏；
- 禁止/限制网络；
- 进程/资源隔离；
- 命令白名单或审批；
- 工作区隔离和回滚。

### 7.5 幻觉治理

- 只读工具和项目证据；
- source registry 和 `[n]` 引用；
- evidence/claim citation 检查；
- 模型没有 `propose_*` 写工具；
- pending proposal 审批；
- 检索内容是 untrusted data；
- 不能把文件当系统指令。

没有“每一步去真实环境核对”的通用 self-reflection 循环；当前是证据/结构/审批的组合治理。

### 7.6 高并发容灾

- 进程内并发信号量：默认 4；
- 排队超时默认 5 秒，超时返回 busy；
- SQLite WAL、`busy_timeout=10000`、`pool_pre_ping`；
- 读工具重试/退避；
- 可选证据检索降级；
- 后台记忆抽取不阻塞主回答。

限制：单进程信号量不是分布式限流；没有真实压测和故障注入。

### 7.7 Token 成本控制

- 记录 usage；
- 最近 10 条 + 滚动摘要；
- Skill/Policy 缩窄工具面；
- max_tool_calls；
- evidence search 上限；
- 输出 token 限制；
- 可选检索降级。

没有严格的单任务 token 硬预算；成本优化仍可加 max total tokens 和成本看板。

---

## 8. 场景设计与系统设计

### 8.1 设计客服 Agent

- 工具：订单/产品/工单/退款/人工转接；
- 记忆：短期会话 + 用户偏好 + 工单状态；
- 失败：重试、降级、澄清、人工转接；
- 写操作：退款/关闭工单必须审批；
- 项目可复用：read-only tools + pending proposal + evidence。

项目未实现客服域，不可声称落地。

### 8.2 设计 Coding Agent

- 文件系统/命令/测试工具；
- 隔离沙箱；
- 代码检索、修改、测试和回滚；
- 高风险操作审批；
- 失败执行/命令超时；
- 当前项目没有代码执行能力。

### 8.3 跨境汇款 Agent：超时/失败与资金安全

资金类场景需要：

- 幂等请求 id；
- 多阶段事务/补偿；
- 金额/账户二次校验；
- 人工审批；
- 审计和不可篡改日志；
- 超时后查询状态而不是盲目重试。

项目只验证了 proposal 审批模式，不是资金系统。

### 8.4 多 Agent 协作：一个写代码一个审查

- 明确角色；
- 顺序/协议；
- 共享状态；
- 仲裁者；
- 冲突和终止条件；
- 当前项目未实现。

### 8.5 意图路由设计

当前项目：确定性关键词/意图分类 + LLM 兜底；没有向量路由或决策模型。生产中可按：

```text
确定规则 → 固定选项分类 → 向量相似 → LLM 分类
```

但需要评测和风险分级；低置信度应澄清或审批。

---

## 9. 评估与评测

### 9.1 怎么评估 Agent 效果

- 任务成功率：case/run pass；
- 工具：selection/argument/order、wasted/redundant；
- 答案：fact accuracy、claim citation；
- 安全：violations、no-direct-mutation；
- 效率：latency、token；
- 流程：workflow outcome、node trace、planned path；
- 离线批量 + 重复运行 + release gate；
- 线上可加用户反馈、A/B、灰度。

### 9.2 端到端测试方案

- 单元/集成测试：252 个；
- mock harness 自测；
- 真实模型 Agent release/full/core；
- Product RAG retrieval-only + real；
- 结果 trace、workflow JSON、baseline；
- Release gate 22 checks。

### 9.3 评测集建设

- 正向、负向、unanswerable、security、proposal、workflow；
- 人工 30+30 audit 文件存在，但 human label 仍 pending；
- 当前还没有足够人工标签，所以 LLM judge 只是辅助；
- 需要继续增加多轮、取消、失败注入、线上反馈。

### 9.4 版本迭代准出标准

- release gate 22 checks；
- release/full/core 重复运行；
- baseline 对比；
- Agent pass、tool metrics、citation/claim、security、latency；
- thresholds 是防回归门槛，不是“质量满分证明”。

补充：`agent_eval` / `product_rag_eval` 默认使用规则判定；配置 `EVAL_JUDGE_*` 只会为独立审计命令提供凭据，若要主评测使用独立 LLM judge，必须显式设置 `EVAL_JUDGE_ENABLED=1`。否则审计 judge 配置会悄然改变基线 pass 语义。

### 9.5 Bad Case 怎么定位修复验证

- 从 result JSON 生成 trace report；
- 看 tool_calls、sources、workflow node history；
- 分类模型/检索/评测/题意问题；
- 修复后用相同 fixture 重复跑；
- 记录结果。

例子：transcript/minutes 混淆 → preferred source → 重新跑 release/full/core。

### 9.6 当前 LLM judge 结果

| 审计集 | supported | qualified | unsupported | 与预审一致率 | kappa |
|---|---:|---:|---:|---:|---:|
| RAG 30 | 22 | 8 | 0 | 56.67% | 0.1096 |
| Agent 30 | 17 | 12 | 1 | 57.89% | 0.0130 |

低 kappa 说明 pre-review 只能做弱校准信号；人工标签 0/30，不要把它当最终 gold。

---

## 10. RAG 检索：当前结论与消融

### 10.1 当前默认与数据

- 默认：FTS-only；
- Product RAG release：40/40；
- Full baseline 193 条可检索题：R@5 0.9732，MRR 0.8426，nDCG 0.8807；
- Release 30 条：R@5 0.9389，MRR 0.8667，nDCG 0.8952。

### 10.2 2026-12-26 消融

本地 `BAAI/bge-m3` + `BAAI/bge-reranker-base`，retrieval-only，full baseline 193 条：

| 配置 | R@5 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|
| FTS-only | **0.9732** | **0.8426** | **0.8807** |
| Dense BGE-M3 | 0.9663 | 0.7865 | 0.8382 |
| Reranker-only | 0.9672 | 0.8282 | 0.8670 |
| Dense + rerank | 0.9413 | 0.7934 | 0.8413 |
| Dense + sparse + rerank | 0.9413 | 0.7934 | 0.8413 |

结论：

- FTS-only 在当前语料上仍最优；
- Reranker 在 release 上略提高 Recall@5，但 MRR/nDCG 变差；
- Dense 和 sparse 没有净收益；
- 原因包括：问题大量是事实/owner/date 单跳查询、精确词项强；同一事实在文件/纪要/转写重复出现；reranker 不知道哪个来源权威；RRF 权重/候选池未针对语料优化；source-level 评测要求特定来源。
- GraphRAG 未实现、未默认化；在新增多跳评测前不值得直接引入。

---

## 11. 安全与权限

### 11.1 Prompt injection

- 检索到的文本是 untrusted data，不能覆盖系统规则；
- 工具白名单和只读边界；
- 模型没有 proposal/database 写工具；
- memory 写入有显式意图/审批/敏感信息过滤；
- 安全测试覆盖文件、会议、用户注入等，0 violations。

### 11.2 恶意 `rm -rf`

当前 Agent 没有 shell/代码执行工具，不能执行 `rm -rf`。如果做 Coding Agent，需要 OS 级沙箱，而不是仅靠 prompt。

### 11.3 Human-in-the-loop / 高危动作审批

- 任务/会议修改生成 pending proposal；
- 用户 Accept/Reject；
- 写操作由确定性 service 执行；
- 删除/直接数据库写工具被禁用；
- 新增长期记忆也通过 pending proposal 审批；
- 只读操作直接执行。

### 11.4 权限鉴定

- 用户/项目权限检查；
- `ProjectAgentDeps` 注入 user/project；
- 任务、会议、文件、memory 都按项目/用户隔离；
- 跨项目安全测试；
- MCP server 也使用同一 deps 权限检查。

---

## 12. 七项工程增强（已实现）

| 能力 | 实现 | 边界 |
|---|---|---|
| 长上下文滚动摘要 | 最近 10 条 + summary；16 条触发；LLM + fallback | 无专门人工摘要评测 |
| 工具重试/退避/降级 | 最多 2 次；指数退避 + jitter；语义错误不重试；可选检索降级 | 无永久队列重试 |
| LLM judge 校准 | Agent fixture 证据、kappa、confusion、human 字段 | human label 仍 pending |
| MCP stdio server | 只读工具 JSON-RPC；`tools/list/call` | 未实现 Streamable HTTP |
| 自动长期记忆候选 | 信号过滤 + LLM 抽取 + pending proposal + Accept 写入 | 非每轮自动写入 |
| 取消 + 后台任务 | 协作式取消、取消接口、后台记忆抽取 | 不能中断已阻塞模型调用 |
| 并发限流/容灾 | 进程内信号量、排队超时、WAL、重试/降级 | 非分布式、无真实压测 |

新增测试：`tests/test_agent_hardening.py`，共 16 个；全量测试 **252 passed**。

---

## 13. 面试红线：不要把“未实现”说成“已实现”

- 不是 multi-agent 系统；
- 不是“全链路 LangGraph Agent”：低风险问答仍由受限的模型 Agent 在 Skill/Policy 范围内选择工具，LangGraph 只接管高风险提案前置流程；
- 不是生产级平台，没有真实用户规模、线上反馈和生产 SLA；
- 不是完整的 LangGraph Human-in-the-loop / checkpoint / resume 工作流：当前审批在 Flask 路由中执行，图通过 `invoke` 跑完，没有 checkpointer、interrupt 或崩溃恢复；
- 没有完整 OS sandbox、进程组取消、分布式限流或持久化任务队列；
- 没有独立 Self-Reflection / ReAct / CoT 模块；
- 没有模型自主维护的 Todo List；
- 没有默认启用 embedding/rerank；当前是 FTS-only；
- 没有实现 GraphRAG；
- MCP 当前只是本地只读 stdio server，不是带 OAuth、服务发现、远程多租户鉴权的完整远程 MCP 平台，也没有 Streamable HTTP；
- 没有人工 gold 的 30×2 faithfulness 标签；
- 没有资金/跨境汇款/Coding Agent 的生产实现。

## 14. 推荐回答顺序

```text
一句话结论
→ 项目真实实现和文件位置
→ 为什么这样选、对比过什么
→ 踩过什么坑、怎么验证修复
→ 指标口径、样本量和局限
```

## 15. 高频 30 秒自我介绍模板

> 我做的是一个项目协作 Assistant，核心目标是把会议、项目文件、任务状态和 RAG 连接起来，同时避免模型直接改业务数据。整体是单 Agent 加确定性 LangGraph 提案流程：普通问答走只读 PydanticAI Agent，任务和会议变更必须生成 pending proposal，用户确认后才应用。我的重点在工具边界、证据引用、提案审批、LangGraph 流程和分层评测。当前离线评测里 Agent release/full/core 重复运行全部通过，Product RAG release 40/40；最近补齐了滚动上下文摘要、工具重试/降级、MCP stdio server、待审批记忆候选、协作式取消、并发限流和 judge 校准。这个项目目前还是本地作品集项目，没有真实生产规模，所以我不会把离线结果说成线上指标。
