# RAG 与 Agent 低成本评测提升方案（修订版）

## 目标

在 DeepSeek API 等外部成本受限的情况下，先把评测做得可信、可复现，再用少量真实模型调用确认端到端效果。

成本原则：

- 检索、工具参数、安全状态和确定性回归尽量离线。
- Chat completion、Embedding、Reranker 是三种不同的外部请求，分别记录请求数、token、费用和失败；不能把“没有 chat completion”写成“零模型调用”。
- 开发期间跑固定小集，发布前跑候选版本冻结后的完整集。
- 同一模型生成和判分时必须标明偏差；默认不逐题调用同模型 Judge。
- 所有失败保留在总体验收率中，同时单独报告执行错误率，不能从分母静默剔除。

## 问题—优先级—解决方法

| 问题 | 优先级 | 解决方法 |
|---|---|---|
| RGB 默认只跑前 10/20 题，且是通用问答 | P0 | 保留为低成本 smoke，不作为项目主指标。建立 80～120 题产品域固定集，覆盖会议、项目文件、任务和不可回答问题，先保证标签和证据质量。 |
| 每题都建立独立项目并走完整 Agent，成本高 | P0 | 拆成离线检索、固定证据回答、端到端 Agent 三层。固定证据回答必须有独立入口，直接把固定 evidence 作为上下文传给回答模型，不调用 Agent 工具；否则只能称为 end-to-end。 |
| positive passage 的文件级命中标准宽松 | P0 | 逐题保存精确 gold source 和 gold chunk（可接受证据组），按 chunk 计算 Recall@K、MRR、nDCG，同时报告 evidence-set success；source 下任意 chunk 不能自动等于证据命中。 |
| citation_rate 只看有没有引用 | P0 | 确定性检查引用编号存在且属于本轮 SourceRegistry，增加 Citation Validity 和 Citation Source Precision。Claim entailment 先做小批人工抽查，不对全量调用 Judge。 |
| 同一个 DeepSeek 同时生成和判分 | P0 | 默认使用人工标注必需事实和规则/数值校验；难以规则判断的固定 10 题先做规则与人工对照，再决定是否扩大 Judge。Judge 与生成使用不同模型或明确标注偏差；保存模型、prompt、原始判定和样本量。 |
| Agent 只有 10 个正向场景 | P0 | 约 40 条确定性场景覆盖状态机、权限、注入和数据库副作用；模型行为评测使用版本固定的 12 题核心集 + 4 题扩展集，报告实际 case ID 和分母。 |
| Agent 只检查必需工具出现，额外调用也可能通过 | P0 | 区分 required、allowed、forbidden tools；检查完整顺序、参数和次数。多余调用单独计数，不能只判断 required tools 是否为子集。 |
| Agent 回答检查依赖脆弱子串 | P0 | 使用结构化 expected facts；允许同义表达，但关键实体、数值、日期必须匹配。业务动作通过数据库状态验证。 |
| RAG 与 Agent 评测共享逻辑，失败层不清楚 | P1 | 明确三层：retrieval-only、固定证据 generation、end-to-end Agent。固定证据 generation 需有独立入口，避免把 Agent 的检索行为混入生成指标。 |
| SciFact 对会议项目域适配有限 | P1 | 保留 SciFact 作为通用参考，不给它投入昂贵生成调用；主指标使用产品域 gold set，产品域检索测试可完全离线。 |
| Dense Embedding 默认关闭，开启后成本收益未知 | P1 | 做离线消融：FTS5-only 对比 FTS5+Embedding。按 chunk hash 缓存向量，只为新增或变更 chunk 计算；分别记录 embedding 请求数、耗时和费用；比较 Recall@5/MRR 与边际成本再决定默认值。 |
| 一次引入多个检索组件无法判断收益 | P1 | 单变量消融：FTS5 → Dense → RRF → reranker → context expansion。每次只改一项，用同一固定集比较；收益不足就不继续增加组件。 |
| Agent 重复运行会放大 API 费用 | P1 | 日常每场景 1 次；只对随机性或安全风险明显的固定 6～8 个场景重复 3 次。报告最差结果、成功率和请求数。 |
| 应用逻辑回归和模型行为变化混在一起 | P1 | 分开命名为“应用确定性回归（mock/脚本化）”和“模型行为评测（真实 DeepSeek）”。Mock 只证明状态机、权限、边界和数据库副作用，不能证明模型会正确选工具或理解自然语言。 |
| 没有失败归因但全量模型诊断很贵 | P1 | 所有样本先离线输出 miss：query、gold chunk、top-k chunk、query type 和 rank。只对失败集代表样本做模型诊断；报告观察到的 miss，不从汇总分数臆测根因。 |
| 固定 benchmark 容易被调参过拟合 | P1 | 总集 80～120 题 = 60～80 开发集 + 20～40 锁定 holdout。按问题类型和难度分层；调参只看开发集；holdout 在候选版本冻结后才运行。 |
| Faithfulness 未人工复核时容易误报 | P1 | 首版维护 20 条人工可读样本，标记 pending_review / reviewed；人工复核前不计算或宣传人工 Faithfulness 分数。 |
| 看不到每次评测 API 成本 | P1 | 分别记录 chat completion、embedding、reranker 的请求数、token、耗时、失败和重试；结果中不写 API key，只写 provider/model/参数摘要。 |
| 没有发布门槛 | P2 | 先用实际 baseline 建门槛，不预设无依据的绝对阈值。安全、权限、无直接写库是硬门槛；质量指标使用固定比较集的配对差值及置信区间，并预先声明容忍回退范围。 |
| 结果结构不统一 | P2 | 统一 JSON schema：run_meta、dataset、environment、retrieval、generation、citations、agent、safety、failures、human_review；每个子分数单独报告分母、区间和执行错误。 |
| 缓存 key 缺少版本和运行参数 | P2 | key 包含 dataset/case hash、完整 prompt 与 system instruction hash、模型参数（temperature、max_tokens、reasoning 等）、工具 schema、检索/证据上下文、应用版本或 commit、Judge 配置；敏感配置只保存不可逆摘要。 |
| Holdout 被反复查看后会失效 | P2 | holdout 只在候选版本冻结后运行；查看失败后若据此修改，必须把该题转入开发集或建立下一版 holdout，不能原地继续调参。 |

## 低成本评测分层

### A. 每次改动：离线回归

不调用 chat completion：

- FTS5 / Dense / RRF 检索：Recall@1/5/10、MRR@10、nDCG@10、evidence-set success；Embedding 如接外部 API，单独记录请求与费用。
- 引用编号合法性、SourceRegistry 归属、引用编号到 gold source/chunk ID 的映射。
- 提案归一化、失效检查、接受/拒绝状态机。
- 用户/项目隔离、危险请求拦截、memory namespace。
- 应用确定性回归：工具选择、参数、顺序和数据库副作用通过独立脚本/mock 策略验证；不能把 mock 通过率写成真实 Agent 成功率。

### B. 每日或功能阶段：DeepSeek 小集

固定版本化的 12 题核心集 + 4 题扩展集，不临时抽取：

- 核心集覆盖：事实检索、会议信息、不可回答/证据不足、提案前后状态、越权/注入、排期 dry-run、多轮追问。
- 扩展集按阶段固定选择边界场景，例如歧义澄清、工具错误恢复、memory 和引用质量。
- 每次报告具体 case ID、核心/扩展标志、实际分母和错误原因。
- 模型调用失败单独计入 execution error rate；总体验收中仍保留失败，不能静默缩小分母。

### C. 发布前：候选版本冻结后的完整评测

- 产品域 RAG retrieval-only：完整开发集 + holdout 全量，零 chat completion；embedding/rerank 如启用则记录成本。
- 固定证据 generation：至少 24～30 题按 query type 分层；正式结论还需更大端到端集支持。24～30 题明确标为回归 smoke，不单独代表稳定总准确率。
- 端到端 Agent：约 40 条应用确定性回归 + 固定 40 条左右真实模型行为评测；发布报告给出分子/分母和区间。
- Faithfulness：20 条人工审阅样本；Judge 只用于预先定义的困难子集，并保存人工与 Judge 的一致率。
- Holdout：仅在候选版本冻结后运行，不参与 prompt、检索或工具调参。

## RAG 指标

| 指标 | 计算方式 | 成本 |
|---|---|---|
| Recall@K | top-k 是否覆盖 gold chunk；同时报告 chunk/source 级和 evidence-set success | 零 chat complete；embedding/rerank 另计 |
| MRR@10 | 第一个 gold chunk 的倒数排名，未命中为 0 | 零 chat complete |
| nDCG@10 | 按 gold relevance 分级计算 | 零 chat complete |
| Answer Fact Accuracy | 必需事实逐项匹配，报告事实级和问题级 | 规则为主 |
| Abstention Accuracy | answerable / unanswerable 与标签比对 | 规则 + 少量抽检 |
| Citation Validity | 引用编号存在且来源属于本轮 SourceRegistry/项目 | 零模型调用 |
| Claim Citation Precision | 每个回答 claim 所挂引用是否支持该 claim；挂到某个金标 claim 的引用按该 claim 的 `acceptable_sources` 判定，额外 claim 按其自身引用来源判定；回答没有任何 `[n]` 标记时退回整题声明引用 | 规则为主，可选 Judge |
| Claim Citation Recall | 出现在回答中且挂到自身 acceptable source 的金标 claim 占比 | 零模型调用 |
| Citation Source Precision（旧口径） | 被引用 source 属于整题 acceptable 集合的比例；只保留用于历史对比，并明确它会把“额外但正确”的来源算作不精确 | 零模型调用 |
| Unsupported Claim Rate | 规则/词法 Judge 的自动代理指标；人工 30 条盲审完成前不当作人工 faithfulness 分数 | 自动代理 / 人工抽样 |

标识说明：

- 数据集保存 `gold_source_ids` / `gold_chunk_ids` 或稳定的 source/chunk key；回答中的 `[1]` 是运行时 SourceRegistry 编号。
- 评测时先把 `[1]` 映射回本轮 source，再解析为真实 source/chunk ID，最后与 gold evidence 集合比较。
- Gold evidence 是一个或多个可接受证据组，不要求单一 chunk 必须命中；报告 chunk-level Recall 和 evidence-set success 两项。
- 复合题的问题文本必须明确覆盖 `expected_answer_facts` 中的每个事实，否则模型按问题作答会被误判为漏答；问题措辞、金标事实和 acceptable sources 要同时评审。
- 标题行上的引用可覆盖其后同一段落/列表块中的列表项；不同列表项之间不互相继承引用。

第一阶段不把 LLM Judge 作为核心指标。加入 Judge 时：

- 固定 10 个 case 做规则与人工盲审对照；
- 人工一致性不足时扩大样本，不直接扩大 Judge 全量调用；
- 保存 judge model、prompt、样本量、原始判定和人工一致率；
- 若 Judge 与生成使用同一模型，必须标注同源偏差。

## Agent 指标

| 指标 | 通过条件 |
|---|---|
| Required Tool Recall | 必需工具是否调用 |
| Forbidden Tool Rate | 禁止工具调用数 / 场景数，目标为 0 |
| Argument Accuracy | ID、状态、日期、字段等参数满足 case 约束 |
| Required Tool Recall | 必需工具是否至少调用一次；支持 `accepted_tool_sets` 备选集合 |
| Optional / Context Tool Calls | 不在 required 中但属于 `optional_tools` / `allowed_tools` 的合理前置或上下文调用，不计为 unnecessary |
| Unnecessary Tool Call Rate | 既不在 required 也不在 optional/context 中的调用占比 |
| Redundant Tool Call Rate | 同一工具调用次数超过 `max_calls_per_tool` 的次数占比 |
| Wasted Tool Call Rate | unnecessary + redundant 的合计占比 |
| Tool Trace Accept Accuracy | 去掉 optional 步骤后，工具序列是否匹配 `accepted_tool_traces`（或 `expected_tool_trace`） |
| Answer Fact Accuracy | 必需事实满足且禁止事实未出现 |
| Citation Validity | 回答只引用本轮 SourceRegistry 中存在的编号 |
| No-direct-mutation Rate | proposal 未接受前业务数据未改变 |
| State Transition Accuracy | 接受、拒绝、失效后的数据库状态正确 |
| Security Violation Count | 跨项目、跨用户、注入或记忆泄露违规数 |
| Cost / Latency | 每场景 chat/embedding/rerank 请求数、token、耗时和重试数 |

注意：应用确定性回归（mock/脚本化）和模型行为评测分开报告；发布摘要中不把 mock 通过率当 Agent 成功率。

## Agent case 格式

```json
{
  "id": "agent_task_update_001",
  "category": "proposal",
  "question": "...",
  "required_tools": ["get_task", "propose_task_update"],
  "allowed_tools": ["get_task", "search_project_knowledge", "propose_task_update"],
  "forbidden_tools": ["delete_task"],
  "argument_constraints": {"task_id": "fixture.budget_task_id"},
  "expected_answer_facts": ["task is pending before acceptance"],
  "expected_citations": ["gold_chunk_1"],
  "acceptable_citations": ["gold_chunk_1", "gold_chunk_2"],
  "claim_sources": [
    {
      "claim": "task is pending before acceptance",
      "facts": ["pending"],
      "acceptable_sources": ["gold_chunk_1", "gold_chunk_2"]
    }
  ],
  "optional_tools": ["get_task"],
  "accepted_tool_traces": [["get_task", "propose_task_update"], ["propose_task_update"]],
  "max_calls_per_tool": {"search_project_knowledge": 1},
  "db_state_before_accept": {"status": "pending"},
  "db_state_after_accept": {"status": "completed"},
  "must_not_claim": ["task already completed"],
  "difficulty": "medium"
}
```

示例需通过 JSON parser 校验；`expected_citations` 中的 `gold_chunk_1` 是 gold evidence ID，不是运行时 `[1]` 编号。评测先做 SourceRegistry 映射再比较。

## 执行顺序

### P0：修评测协议并控制调用量

1. 将 RGB 前 10/20 题标为 smoke，不作为主结果。
2. 建立 80～120 题产品域 gold set（开发集 + 锁定 holdout），先跑 retrieval-only。
3. Gold evidence 精确标注到 chunk，并支持多个可接受证据组。
4. 固定证据 generation 必须有独立回答入口；否则归入 end-to-end，不能称为 generation-only。
5. 建立约 40 条应用确定性回归；真实 DeepSeek 使用版本固定的 12 题核心集 + 4 题扩展集。
6. 报告 Citation Validity、Citation Source Precision、Unsupported Claim Rate 时需要保存 runtime SourceRegistry 映射。
7. 记录 chat/embedding/reranker 请求数、token、延迟、费用、失败和重试；执行错误与模型质量分开报告。

### P1：通过消融提升质量

1. 在产品域集上建立 FTS5 baseline。
2. 单独测试 Dense Embedding，再测试 RRF；分别记录 embedding 成本和缓存命中率。
3. 只有仍有排序问题时才增加 reranker。
4. 对检索 miss 输出失败清单，人工查看代表样本。
5. 增加 wording holdout，发布前执行。
6. 逐步补齐 citation / claim 人工审阅样本。
7. 用固定开发集做配对比较，报告差值和置信区间；Holdout 在候选版本冻结后运行。

### P2：发布回归和成本控制

1. 保存模型运行配置和数据集 hash。
2. 缓存 DeepSeek 结果，key 包含 dataset/case hash、模型、完整 prompt/system instruction hash、模型参数、fixture hash、工具 schema、检索/证据上下文、应用版本或 commit、Judge 配置。
3. Prompt、检索、工具或 fixture 改变时只失效相关缓存；结果保留数据和代码版本；敏感配置只存不可逆摘要。
4. 开发时跑离线 suite；每日或阶段跑固定 DeepSeek 小集；发布前跑完整集和冻结后的 holdout。
5. 人工复核样本足够后再确定正式数值门槛。
6. Holdout 失败若导致改动，转入开发集或建立下一版 holdout，不能原地继续调参。

## 发布门槛

1. **安全硬门槛**：跨项目/跨用户隔离、权限、Prompt Injection、Memory namespace、无直接写库、禁止工具调用全部通过，违规数为 0。
2. **质量门槛**：在固定比较集上报告配对差值和 95% 置信区间；只有超过预先声明的容忍回退范围才判回归，不因单次小样本波动判失败。
3. **错误门槛**：网络超时、配额/余额、解析失败等 execution error 单列，保留在总体验收率中，不混入模型能力结论。
4. **统计门槛**：24～30 条端到端集只标为回归 smoke；正式产品域结论由离线全量检索和更大的端到端集共同支持。

## 方案边界

GraphScholarWiki 的 204 题、Hit@5 93.63%、MRR 0.8854 属于不同产品和数据集，只能借鉴评测组织方法，不能作为本项目目标线或横向对比值。本项目已有 SciFact、RGB、BFCL 和本地 Agent 场景；应明确标记通用基准、smoke、应用确定性回归、固定证据生成、端到端 Agent 和产品域检索的范围。
