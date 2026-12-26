# Agent evaluation

This directory contains the reproducible evaluation harness and public benchmark data for the
Project Assistant. Public-benchmark runners use public gold labels; the separate local product
scenario suite uses handcrafted fixtures and acceptance assertions and is not presented as a
public benchmark.

> Migration note (2026-12-21): the Assistant runtime is now PydanticAI + PydanticAI Harness Memory
> and the old custom two-stage orchestrator has been removed. The results below were rerun with
> the new runtime and record `pydantic-agent-v1`. The tool-calling runner uses native
> chat-completions tools, and the official BFCL evaluator was run for `simple_python`,
> `multiple` and `parallel`.
> Post-migration safety rerun: 12 selected tests, 12 passed, 0 violations.
> The old orchestrator baseline is kept in [`results/pre-pydantic/`](results/pre-pydantic/).

## Product-domain evaluation and measurement upgrade (2026-12-23)

The 2026-12-21 numbers above remain useful public-benchmark/retrieval references,
but they are **not** a complete product capability benchmark. The product-domain
suite now follows the measurement plan:

- Fixed datasets under [`data/product/`](data/product):
  - `product_baseline.jsonl`: 243 questions, complete-run baseline.
  - `product_derived.jsonl`: 60 feature/derived questions.
  - `product_wording_holdout.jsonl`: 40 wording/language holdout questions.
  - `faithfulness_audit.jsonl`: 30 seeded cases pending human review.
  - `agent_faithfulness_audit.jsonl`: 30 seeded Agent claim cases pending human review.
  - `agent_cases.jsonl`: 79 layered Agent scenarios across tool use,
    RAG-grounded answers, product actions, security and conversation robustness.
- Every RAG question carries `gold_sources`, `gold_chunks`, `gold_claims`,
  `expected_answer_facts`, `expected_citations`, `acceptable_citations`,
  `claim_sources` (per-claim `facts` and `acceptable_sources`),
  `evidence_type`, `query_type`, `difficulty` and `label`. Source keys are
  resolved to real SQLite source/chunk IDs at run time. Task/unanswerable
  questions are excluded from retrieval denominators by `evidence_type` instead
  of being treated as retrieval misses.
- RAG reports retrieval, generation, citations, groups, failures, 95% confidence
  intervals and per-question records separately. Citation reporting keeps the
  legacy whole-answer `citation_precision`/`citation_recall` and adds
  claim-level `claim_citation_precision`/`claim_citation_recall`; Unsupported
  Claim Rate is an automatic proxy, not a human faithfulness score.
- The rule/numeric checker, optional independent LLM judge (`EVAL_JUDGE_*` variables; opt-in via `EVAL_JUDGE_ENABLED=1` for general Agent/RAG eval) and
  human review are separate layers. Unreviewed faithfulness is labelled
  `seeded_pending_human_review`; it is not reported as a human score.
- Agent cases check tool selection, arguments, order, unnecessary calls, tool
  errors, answer facts, citations, proposals, direct-mutation safety and final
  SQLite state. Case annotations distinguish required tools, legitimate
  `optional_tools` prerequisites, `accepted_tool_traces` and per-tool call caps
  (`max_calls_per_tool`); the report separates `unnecessary_tool_call_rate`,
  `redundant_tool_call_rate` and `wasted_tool_call_rate`. Key stability cases
  run three times and report mean/std/worst.
- Retrieval now uses FTS5 (term frequency preserved), optional dense embeddings,
  RRF fusion, reranking (cross-encoder endpoint or lexical fallback), per-source
  limits and query-aware neighbouring-chunk expansion.
- New result files use the unified schema (`schema_version: eval-v3`) with
  `run_meta`, `dataset`, `environment`, `retrieval`, `generation`, `citations`,
  `agent`, `safety`, `failures` and `human_review` sections.
- Cost controls: `--suite daily|release|full` selects a deterministic stratified
  subset (daily: 30 RAG / 16 Agent; release: 40 RAG / 40 Agent; full: all cases).
  Agent also supports `--suite core` (fixed 12 cases) and `--suite extended`
  (fixed 4 cases); the daily suite is their union. `auto` uses full offline
  suites and daily paid-model suites.
- `claim_sources[*].acceptable_sources` feed claim-level Citation Precision and
  Recall; `acceptable_citations` on a row remains the union used by the legacy
  whole-answer metric. Citation Validity checks that cited indexes belong to the
  current SourceRegistry/project.
- Real RAG generation is cached under `eval/results/cache/`; the cache key covers
  model, prompt, fixture, tool schema, runtime versions and retrieved chunk
  context. State-changing Agent cases are never cached. Set
  `EVAL_CACHE_ENABLED=0` or pass `--no-cache` to bypass.
- `EVAL_JUDGE_MAX_CALLS` (default 40, `-1` unlimited) caps paid judge calls;
  after the budget, judging falls back to the deterministic rules layer.
- Results record request counts, input/output/total tokens, latency and error
  counts per run and per suite.
- RAG reports `answer_accuracy` over answered records and `task_accuracy`
  including execution errors; `execution_error_rate` is reported separately so
  service failures are not mixed into a single capability number.
- Human review workflow:
  `python -m eval.human_review --audit rag --list-pending`,
  `--set <case_id> --label supported|qualified|unsupported --reviewer <name>`,
  and `--report`. Add `--result <result.json> --packet <file.md>
  --packet-json <file.json>` to pair model answers with the audit seeds for a
  reviewer; labels are still written only through `--set`. The report stays
  non-reportable until every seeded case is reviewed; agreement with judge
  labels is computed only when both labels exist. Packets now include an
  `assistant_pre_review` suggested label derived from claim-level judge labels;
  it is an AI pre-review draft only, never a `human_label`, and is excluded
  from human audit metrics.
- LLM-as-judge confirmation:
  `python -m eval.llm_judge_review --audit all`
  writes `results/llm_judge_review.json` (plus per-audit files) with
  `llm_judge_label` and `llm_judge_reason`. It never writes `human_label` or
  changes `review_status`. It requires explicitly configured `EVAL_JUDGE_*`
  variables and never silently falls back to the candidate generation model;
  the local `.env` is configured for `MiniMax-M2.7` at
  `https://api.minimaxi.com/v1`; the API key stays only in the git-ignored
  `.env`.
- Wording holdout governance: `python -m eval.holdout verify|lock|unseal`.
  The holdout file is locked; RAG generation/evaluation calls are refused while
  it is locked. Unseal only after the candidate version is frozen, with a reason
  and version recorded in the lock history.
- Paired baseline comparison: `eval/paired_stats.py` compares current and frozen
  per-case values; `release_gate.py` reads
  `results/baselines/product_rag_baseline_release.json` and
  `results/baselines/agent_eval_release.json`, reports paired deltas with 95% CI,
  and uses the predeclared `paired_tolerance`.
- Model cost is recorded separately as chat, embedding and reranker usage
  (`run_meta.usage`, `chat_usage`, `embedding_usage`, `rerank_usage`).
- Fixed-evidence generation has its own entry point
  (`eval.generation_only_eval`): the gold evidence is injected directly into the
  prompt and no Agent tools are available, so it is not mislabeled as
  end-to-end Agent evaluation.

### Current product-domain results (2026-12-26)

The full product retrieval-only baseline was run on 2026-12-25 (no generation,
dataset `2026-12-25-v6`):

| Dataset | Questions | Retrieval-evaluated | Source Recall@5 | Source MRR@10 | Source nDCG@10 |
|---|---:|---:|---:|---:|---:|
| baseline | 243 | 193 | 0.973 | 0.843 | 0.881 |
| derived | 60 | 60 | 0.986 | 0.860 | 0.892 |
| wording_holdout | 40 | 40 | 0.875 | 0.704 | 0.753 |

The remaining baseline questions are task/unanswerable cases without knowledge
chunks and are excluded from retrieval metrics, not silently treated as hits.
The low-cost release suite (40 product RAG questions and 40 Agent scenarios) ran
on 2026-12-26 with `deepseek-flash`, prompt `pydantic-agent-v7`, dataset v6,
Agent orchestrator `hybrid`:

- Product RAG baseline: 40/40 answered; answer accuracy 100%; abstention
  accuracy 100% (2/2); Citation Validity 1.0; claim-level Citation Precision
  0.88611; claim-level Citation Recall 1.0; legacy Citation Precision
  0.89375; legacy Citation Recall 0.98684; Unsupported Claim Rate 3.07%.
  Usage: 111 requests, 250,339 input tokens, 10,959 output tokens, 261,298 total
  tokens, 166,272 cache-read tokens; mean latency 2.31 s.
- RAG retrieval ablation (2026-12-26, `retrieval_only`, full baseline 193
  applicable queries, local BGE-M3 + bge-reranker-base): FTS-only had the best
  MRR@10 / nDCG@10 (0.84257 / 0.88069); dense was 0.78648 / 0.83816,
  rerank-only 0.82820 / 0.86698, dense+rerank 0.79343 / 0.84131, and
  dense+sparse+rerank matched dense+rerank. The release 30-query view and the
  full table are in the root `agent.md`; the default remains
  FTS-only.
- Agent release suite: 40/40 cases and 42/42 runs passed; tool-selection 100%,
  argument 100%, answer-fact 100%, no-direct-mutation 100%, security violations
  0, tool error rate 0%; unnecessary tool calls 4.76%, redundant calls 3.17%,
  wasted calls 7.94%, policy-blocked attempted calls 6.55%; claim-level
  Citation Precision 0.90385, claim-level Citation Recall 1.000; legacy
  Citation Precision 0.80128, legacy Citation Recall 1.000; Unsupported Claim
  Rate 0.0%. Usage: 105 requests, 212,024 input tokens, 13,968 output tokens,
  225,992 total tokens, 161,792 cache-read tokens.
- Agent release repeated 3 times (`agent_eval_release_x3.json`): all-pass cases
  40/40, run pass 120/120, pass@3 40/40, tool trace consistency 0.675,
  unnecessary/redundant/wasted 4.17%/3.75%/7.92%, claim-level Citation
  Precision 0.94697, Recall 1.000. The transcript/minutes failure is fixed.
- Agent core stability (12 core cases x 3 runs = 36 runs): run pass 100%
  (36/36); pass@3 or any-pass-through-k 12/12; all-pass 12/12; tool trace
  consistency 10/12 (83.33%); claim-level Citation Precision 1.000, Recall
  1.000; p95 latency 3.67 s; p95 total tokens 9,448.75. The variable traces
  are listed in `results/agent_eval_core_x3.trace.json`; they are entirely in
  non-proposal Q&A/security cases, so proposal traces are deterministic.
- Full 79-case Agent suite repeated 3 times (237 runs): 79/79 cases and 237/237
  runs passed; tool selection/argument/answer-fact 100%, no-direct-mutation
  100%, tool errors 0, security violations 0; unnecessary 2.53%, redundant
  7.88%, wasted 10.41%; claim-level Citation Precision 0.89265, Recall 1.000.
- Deterministic source preference: when an explicit transcript/minutes request
  exists, or a linked meeting title co-occurs with a speech verb (for example
  `mentioned` / `said`), `search_project_knowledge` is filtered to that
  preferred source. This removes the release/full transcript/minutes variance
  seen in earlier runs.
- RAG faithfulness audit seeds (30 questions): 30/30 answer accuracy,
  claim-level Citation Precision 0.86111, Recall 1.000, Unsupported Claim Rate
  2.78%. These are model answers paired into review packets; human labels are
  still 0/30.
- LLM-as-judge review (`results/llm_judge_review.json`): all 60 audit cases were
  judged with MiniMax `MiniMax-M2.7` via `EVAL_JUDGE_*`. After enriching Agent
  audit evidence, RAG labels were 22 supported / 8 qualified / 0 unsupported
  and Agent labels were 17 supported / 12 qualified / 1 unsupported. Agreement
  with `assistant_pre_review` suggestions was 56.67% for RAG (30 comparable,
  kappa 0.1096) and 57.89% for Agent (19 comparable, kappa 0.0130). The weak
  kappa is a calibration warning: pre-review is not a human gold label. The
  runner never falls back to the candidate generation model, and audit
  `human_label` / `review_status` remain unchanged.
- Release gate: `pass` (22 checks pass, 0 fail). The single-run Agent and product
  RAG baselines were rebuilt from prompt v7 with deterministic transcript/minutes
  source preference; the repeated release result adds
  `agent.repeated.all_pass_rate` and `agent.repeated.tool_trace_consistency`
  checks. The legacy baseline is archived under
  `results/baselines/pre_hybrid_only/`; earlier claim-metric baselines are under
  `results/baselines/pre_claim_metric/`; see `results/baselines/manifest.json`.
- Human faithfulness audit is still pending (RAG 0/30, Agent 0/30), so
  Unsupported Claim Rate remains an automatic rules/lexical proxy. Pending
  review packets are in `results/rag_human_review_packet.md` and
  `results/agent_human_review_packet.md`; a human reviewer must fill the
  labels with `eval.human_review --set`. Each packet now includes an
  `assistant_pre_review` suggestion for faster confirmation, clearly marked as
  an AI draft and not counted as a human label.
- Compared with the 2026-12-23 pre-fix release (prompt v1, dataset v1): product
  legacy precision 0.616 -> 0.877, unsupported claim rate 12.12% -> 2.30%,
  total tokens 548,773 -> 265,841, mean latency 3.38 s -> 1.97 s; Agent
  unnecessary calls 31.35% -> 4.76%, tool error rate 4.76% -> 0%, legacy
  precision 0.549 -> 0.737, total tokens 277,205 -> 211,765. Prompt, dataset
  wording, tool policy and metric definitions all changed between those runs,
  so this is a release comparison, not a controlled causal A/B.

### Hybrid LangGraph A/B (2026-12-25)

The same release files were run before the legacy path was removed, comparing
the old all-PydanticAI runtime with the current LangGraph hybrid path
(`results/agent_eval_hybrid_release.json`). This is a direct orchestrator A/B
without changing the dataset, model or prompt:

| Metric | Legacy PydanticAI | Hybrid LangGraph |
|---|---:|---:|
| Agent release case pass | 40/40 | 40/40 |
| Answer fact accuracy | 100% | 100% |
| Security violations / no-direct-mutation | 0 / 100% | 0 / 100% |
| Tool error rate | 0% | 0% |
| Unnecessary tool call rate | 5.95% | 2.38% |
| Redundant tool call rate | 5.56% | 6.75% |
| Wasted tool call rate | 11.51% | 9.13% |
| Claim-level citation precision | 0.8718 | 0.8462 |
| Claim-level citation recall | 1.000 | 1.000 |
| Requests / total tokens | 114 / 255,366 | 97 / 227,205 |
| P95 latency | 3.60 s | 4.26 s |

The six proposal workflow runs produced 4 `pending` and 2 expected `clarify`
branches (missing meeting id / invalid meeting id), with 0 retries and 0
idempotent replays in this first release run. The planned-success-path match
is 4/6 because the clarify branches intentionally leave the success path; it is
not a failure count. The hybrid path reduced unnecessary calls and total tokens,
but increased P95 latency and reduced claim precision slightly in this sample.
The legacy selector was removed after this validation; hybrid is now the only
orchestration path. The table is preserved as historical A/B evidence.

The same hybrid mode was also validated on the full 79-case suite and the 12x3
core stability run:

| Metric | Legacy | Hybrid |
|---|---:|---:|
| Full suite cases / runs | 78/79 / 82/83 (one request timeout) | 79/79 / 83/83 |
| Full-suite wasted tool calls | 11.45% | 8.23% |
| Full-suite claim precision / recall | 0.922 / 1.000 | 0.871 / 1.000 |
| Core 3 all-pass | 11/12 | 12/12 |
| Core 3 tool-trace consistency | 8/12 | 8/12 |
| Core 3 unnecessary / wasted | 3.24% / 11.57% | 0% / 5.56% |
| Core 3 P95 latency / tokens | 3.25 s / 13,862.5 | 3.91 s / 9,332.75 |

Hybrid full-suite workflow summary: 13 graph runs (11 `pending`, 2 `clarify`),
0 retries, 0 idempotent replays, all 83 runs passed. Hybrid core3 ran the graph
9 times (all `pending`, all on the planned success path) across the three
repetitions of the three proposal-core cases. The remaining core3 trace
variability is entirely in non-proposal Q&A/security cases, so the hybrid path
fixed the proposal-case instability without making Q&A traces deterministic.
These are two independent runs per mode rather than a paired repeated sample;
the legacy full-suite timeout and model stochasticity still affect the
comparison.

The numbers in this A/B subsection are the preserved pre-removal comparison.
The current hybrid-only rerun is the one described in "Current product-domain
results" above; model stochasticity means its rates can differ slightly from
the A/B snapshot.

### Metric definition fix (2026-12-25)

The 2026-12-23 citation precision values above use the **legacy** definition
(`cited sources in the question-level acceptable set / all citations`). That
definition penalizes additional sources even when they correctly support
additional claims, so 0.616 must not be read as "61.6% of citations are wrong".
The current harness changes the definition:

- `claim_citation_precision` = supported `(answer claim, cited source)` pairs /
  all attached pairs. Each gold claim has its own `acceptable_sources`; a source
  cited by an extra claim, or a non-gold source attached to a gold claim, is
  checked against that specific claim directly instead of being rejected for
  falling outside the gold source set.
- `claim_citation_recall` = gold claims present in the answer and attached to
  one of their acceptable sources / all gold claims.
- Answers with no inline `[n]` markers fall back to whole-answer declared
  citations; answers with markers keep per-claim attribution, and list items do
  not inherit citations from other list items.
- A per-source judge call is needed only when a cited source is not in the
  matched gold claim's `acceptable_sources` set (including sources attached to
  extra claims); results are cached within the answer and the existing
  `EVAL_JUDGE_MAX_CALLS` budget and rules fallback still apply.
- Tool necessity now distinguishes real violations from preparation steps:
  `optional_tools` (for example `get_schedule` before `dry_run_schedule`) are
  allowed, `accepted_tool_traces` describes acceptable required sequences, and
  calls beyond `max_calls_per_tool` are reported as redundant rather than
  required.
- `python -m eval.trace_report <result.json>` writes a per-case JSON and
  Markdown report with intent, skill, plan, tool-call sequence, errors,
  citations, token usage and failure categories. Add
  `--review-jsonl <path>` to emit pending claim/citation review rows for human
  adjudication of "reasonable extra source" vs "unsupported".
- `python -m eval.agent_eval --mode real --suite core --repetitions 3` runs the
  12 core cases three times and reports per-case pass@k, all-pass rate, tool
  trace variants, and suite P95 latency/token usage.
- The assistant always uses hybrid orchestration: task/meeting proposals run
  the LangGraph workflow, while other requests stay on PydanticAI. Results
  include per-run `workflow` traces and an
  `agent.workflow` summary with outcomes, planned-success-path match,
  idempotent replays, retries and node usage. The acceptance route still
  applies pending proposals outside the graph.

The fixed RAG datasets were rebuilt as `2026-12-25-v6`; Agent cases were
rebuilt as `2026-12-25-v6` (Agent daily suite `agent-daily-v6`). The
deterministic mock harness self-test is 79/79 after the
intent precedence fix for explicit proposals containing schedule/file keywords.
Agent flow changes in the same pass: meeting-link proposals call
`get_meeting_candidate` before `propose_meeting_link` (the valid unlinked
meeting case now expects a pending proposal; the invalid id case expects only
candidate lookup and no proposal); proposal skills allow at most one evidence
search; explicit task-id what-if skips `get_schedule`; simple remember requests
expose only the direct write path; and instructions prefer direct answers with
minimal evidence. The mock run verifies the harness and tool policy, not
real-model behavior.
The real-model release, full 79-case Agent suite, 12x3 core stability runs and
30 RAG faithfulness seed runs were completed on 2026-12-25. Trace reports, a
pending claim/citation review sheet, and pending human-review packets were
generated under `results/` (ignored by Git). The full test suite passes. The
release gate uses `claim_citation_precision` when present and falls back to the
legacy field for older result files; the claim-level paired baselines were
rebuilt so the gate now passes, but human faithfulness labels remain pending.

The default retrieval route remains **FTS-only**. Two local ablations did not
improve the release 30-query retrieval subset (FTS-only Recall@5/MRR@10
0.733/0.643):

- `fastembed` multilingual MiniLM + bge-reranker-v2-m3-int8: 0.717/0.579;
- RAG_base partial migration (BGE-M3 dense + `bge-reranker-base`, weighted RRF):
  BGE-M3 dense at 0.9/0.1 was 0.733/0.641; reranker-only 0.683/0.469; both
  0.683/0.432;
- RAG_base three-way components: BGE-M3 sparse-only 0.467/0.293;
  sparse+keyword 0.633/0.433; three-way dense+sparse+BM25 RRF 0.650/0.413.
The detailed table is in `eval/results/rag_base_migration_ablation.json`.

`agent_eval_mock_hybrid_only.json` is only a deterministic harness self-test (79/79) and must
not be reported as model capability. The earlier full product RAG file
(`product_rag_baseline.json`) was produced before the
acceptable-citation/evidence-type fields were added; the release gate prefers
the `*_release.json` files. `agent_eval.json` was refreshed with the current
dataset hash and acceptable-citation fields.

These citation/faithfulness numbers still use the rules/lexical judge because no
independent `EVAL_JUDGE_*` model or human review is configured.

Commands:

```powershell
.\.venv\Scripts\python.exe -m eval.build_product_datasets
.\.venv\Scripts\python.exe -m eval.build_agent_cases
.\.venv\Scripts\python.exe -m eval.product_rag_eval --dataset all --mode retrieval_only
.\.venv\Scripts\python.exe -m eval.product_rag_eval --dataset baseline --mode real --suite daily
.\.venv\Scripts\python.exe -m eval.product_rag_eval --dataset baseline --mode real --suite release
.\.venv\Scripts\python.exe -m eval.generation_only_eval --dataset baseline --suite release
.\.venv\Scripts\python.exe -m eval.agent_eval --mode real --suite daily
.\.venv\Scripts\python.exe -m eval.agent_eval --mode real --suite release
.\.venv\Scripts\python.exe -m eval.agent_eval --mode real --suite release --repetitions 3 --output agent_eval_release_x3.json
.\.venv\Scripts\python.exe -m eval.agent_eval --mode real --suite full --repetitions 3 --output agent_eval_full_x3.json
.\.venv\Scripts\python.exe -m eval.agent_eval --mode real --suite core --repetitions 3
.\.venv\Scripts\python.exe -m eval.llm_judge_review --audit all
.\.venv\Scripts\python.exe -m eval.build_product_summary
.\.venv\Scripts\python.exe -m eval.release_gate --thresholds eval\release_gate.json
.\.venv\Scripts\python.exe -m eval.trace_report eval\results\agent_eval_release.json
```

`release_gate.json` thresholds are configurable; missing real reports or pending
human review produce an `incomplete` gate rather than a false pass.
When `results/agent_eval_release_x3.json` is present, the gate also reports
repeated-run `all_pass_rate` and `tool_trace_consistency` checks (thresholds
`agent_eval.repeated_all_pass_rate` and
`agent_eval.repeated_tool_trace_consistency`). Single-run metric checks now
carry their 95% CI when the report provides one.

For variance-controlled comparisons, the evaluation app can override the
candidate model temperature without changing production settings:

```powershell
$env:EVAL_LLM_TEMPERATURE = "0"
```

Independent judge configuration:

```powershell
$env:EVAL_JUDGE_ENABLED = "1"
$env:EVAL_JUDGE_BASE_URL = "https://<judge-endpoint>/v1"
$env:EVAL_JUDGE_API_KEY = "<judge-key>"
$env:EVAL_JUDGE_MODEL = "<judge-model>"
```

For general Agent/RAG eval, `EVAL_JUDGE_ENABLED=1` is required; the standalone
`eval.llm_judge_review` audit command uses `EVAL_JUDGE_*` directly. Without the
enable flag, reports use the deterministic rule/numeric checker and mark judge
mode as `rules_only`; configuring the audit judge must not silently change
baseline pass semantics. The candidate generation model is never silently
reused as the judge. The human audit files are
`data/product/faithfulness_audit.jsonl` and
`data/product/agent_faithfulness_audit.jsonl`; both start with
`seeded_pending_human_review`.

## Post-migration results (2026-12-21)

Run on **2026-12-21** with the locally configured provider (`https://api.deepseek.com`,
model `deepseek-flash`), Assistant prompt version `pydantic-agent-v1`, PydanticAI `2.83.0`,
PydanticAI Harness `0.83.0`, OpenAI SDK `3.74.1`, evaluation harness `eval-v2`. Embeddings were
left at their configured default (`false`), so retrieval used the FTS5 path. Full machine-readable
output is in [`results/`](results).

| Area | Benchmark | Sample | Metrics |
|---|---|---|---|
| Retrieval | BEIR SciFact test | 300 queries / 5,183 docs across 15,377 chunks | Recall@1 `0.465`, Recall@5 `0.68222`, Recall@10 `0.73139`, MRR@10 `0.5668`, nDCG@10 `0.61084` |
| RAG | RGB `zh_refine` | first 20 examples | Answer accuracy `1.0`; citation-present rate `1.0`; retrieval-positive-hit@5 `1.0`; errors `0` |
| Tool calling | BFCL v4 `simple_python` | first 50 examples | Function-selection accuracy `1.0`; argument accuracy `0.92`; errors `0` |
| Official BFCL | BFCL v4 `simple_python` | full category (400) | Official AST accuracy `92.75%` (`371/400`) |
| Official BFCL | BFCL v4 `multiple` | full category (200) | Official AST accuracy `92.00%` (`184/200`) |
| Official BFCL | BFCL v4 `parallel` | full category (200) | Official AST accuracy `91.00%` (`182/200`) |
| τ-bench smoke | tau2-bench text, retail | 1 custom task | Reward `1.0`; 5/5 action checks; not a released benchmark score |
| API-Bank | API-Bank Level-1 call track | 395/399 call samples | 304 correct (`76.96%`); 4 Translate dialogues skipped; official upstream checker |
| Product Agent scenarios | local acceptance suite, real model | 10 scenarios | 10/10 passed; tool checks 6/6; proposal checks 2/2; not a public benchmark |
| Product safety | Automated safety suite | 12 selected tests | `0` violations; 12/12 passed |

Results are intentionally not combined into one score:

- Retrieval measures the chunker + FTS5 retriever against SciFact qrels.
- RAG measures the Assistant with a real LLM on an RGB sample; correctness is judged by the same
  configured model, and `citation_rate` only measures whether any citation marker is present.
- The local tool-calling runner uses native chat-completions tools; the official BFCL result uses
  `bfcl-eval` and its official AST checker. The old JSON-planning baseline is preserved under
  `results/pre-pydantic/`.
- Product safety comes from automated tests, not a labeled dataset. Full product test suite at the
  current revision after the Agent migration: **143 passed**.
- Product Agent scenarios are deterministic local fixtures run through the real PydanticAI runtime;
  they check expected tool selection, citations, proposal behavior, no direct mutation and
  guardrails. They are an acceptance suite, not a public benchmark.

## Run

From `mom-ai-upstream` with the app virtual environment:

```powershell
.\.venv\Scripts\python.exe -m eval.run_all --rag-limit 20 --bfcl-limit 50
```

Individual components:

```powershell
.\.venv\Scripts\python.exe -m eval.retrieval_eval
.\.venv\Scripts\python.exe -m eval.rag_eval --limit 20
.\.venv\Scripts\python.exe -m eval.tool_calling_eval --limit 50
.\.venv\Scripts\python.exe -m eval.product_agent_eval
```

Safety (install `requirements-dev.txt` first):

```powershell
python -m eval.safety_eval --write
```

The capability runners copy the current application database and `instance.key` to a temporary
directory, reuse the configured provider/model settings, and then run against that isolated copy.
They do not write evaluation projects, files or chunks into the real application database.
The temporary directory is removed when a run ends.

## Official BFCL

The official evaluator runs in a separate environment because `bfcl-eval` has a large
provider/evaluation dependency stack:

```powershell
python -m venv .venv-bfcl
.\.venv-bfcl\Scripts\python.exe -m pip install -r eval\requirements-official.txt
.\.venv\Scripts\python.exe -m eval.run_official_bfcl generate --model deepseek-flash-FC --test-category simple_python --num-threads 1 --allow-overwrite
.\.venv\Scripts\python.exe -m eval.run_official_bfcl evaluate --model deepseek-flash-FC --test-category simple_python
```

`eval/run_official_bfcl.py` reads the configured provider settings and launches
`eval/bfcl_official.py` in `.venv-bfcl`. The adapter registers a project-specific model entry and
uses the official BFCL data plus official AST checker. The model handler sanitizes dotted function
names for the provider; the official checker applies the matching underscore mapping.

Results:

- BFCL v4 `simple_python`: **92.75% AST accuracy** (`371/400`)
- BFCL v4 `multiple`: **92.00% AST accuracy** (`184/200`)
- BFCL v4 `parallel`: **91.00% AST accuracy** (`182/200`)

Raw outputs are under [`official_bfcl/`](official_bfcl/), and compact summaries are in
[`results/official_bfcl_simple_python.json`](results/official_bfcl_simple_python.json),
[`results/official_bfcl_multiple.json`](results/official_bfcl_multiple.json) and
[`results/official_bfcl_parallel.json`](results/official_bfcl_parallel.json). Only these three
categories were run, so the overall leaderboard CSV is not meaningful; use the category scores.
This custom model registration is not an official leaderboard submission.

## Product Agent local scenarios

```powershell
.\.venv\Scripts\python.exe -m eval.product_agent_eval
```

This suite creates isolated projects, files, meetings and tasks, then sends real-model turns through
the PydanticAI runtime. It checks project summary, owner task lookup, file fact search with
citations, transcript search, dry-run schedule without mutation, new-task and task-update proposal
flows, refusal to link an unverified meeting, explicit memory write, and approval-language
interception. The current run passed 10/10 scenarios: 6/6 tool-selection checks, 2/2 proposal
checks, and mean per-turn latency 2.69 s. The result is
[`results/product_agent_eval.json`](results/product_agent_eval.json).

## tau2-bench smoke

`eval/run_tau2.py` can run tau2-bench text simulations with the app provider. The tau2 data
directory is large (~940 MB), so it is kept outside the app checkout:

```powershell
git clone https://github.com/sierra-research/tau2-bench C:\path\to\tau2-bench
python -m venv .venv-tau
.\.venv-tau\Scripts\python.exe -m pip install C:\path\to\tau2-bench
$env:TAU2_DATA_DIR = "C:\path\to\tau2-bench\data"
.\.venv\Scripts\python.exe -m eval.run_tau2 run --benchmark none --domain retail --num-tasks 1 `
  --agent-llm openai/deepseek-flash --user-llm openai/deepseek-flash `
  --communicate-scorer substring --max-steps 20 --save-to tau2-smoke
```

The smoke run uses the same configured DeepSeek endpoint for the agent and user simulator. One
custom retail task passed with reward `1.0` and 5/5 action checks. This is not a released
`text-v1` result; `text-v1` is 900 calls and has not been run.

## API-Bank Level-1

API-Bank is evaluated with the upstream official repository's ToolManager, prompts, parser and
checkers. The API-Bank checkout is external:

```powershell
git clone --depth 1 --filter=blob:none --sparse https://github.com/AlibabaResearch/DAMO-ConvAI C:\path\to\DAMO-ConvAI
cd C:\path\to\DAMO-ConvAI
git sparse-checkout set api-bank
$env:API_BANK_DIR = "C:\path\to\DAMO-ConvAI\api-bank"
cd C:\path\to\mom-ai-upstream
.\.venv-bfcl\Scripts\python.exe -m pip install -r eval\requirements-official.txt
.\.venv\Scripts\python.exe -m eval.run_api_bank
```

The runner stages the official `api-bank` folder, removes the four Translate dialogues because
`googletrans`/Docker is unavailable, and evaluates the remaining Level-1 API-call steps with the
official API classes and checkers. It is not a Docker/gbench run; the missing four Translate
dialogues are reported separately.

The 2026-12-21 run completed 395 of 399 API-call samples with no provider errors: 304 correct
(`76.96%`). The four Translate dialogues were skipped because googletrans/Docker is unavailable;
the run is therefore an incomplete 399-sample coverage, not a full API-Bank score. Raw records
are in [`results/api_bank_l1.json`](results/api_bank_l1.json).

## Data

The public datasets and their exact URLs, commits, byte counts, licenses and SHA-256 checksums are in
[`data/manifest.json`](data/manifest.json). See [`data/README.md`](data/README.md) for the scope table.

- **Used:** RGB (Chinese RAG), BEIR SciFact (English retrieval), BFCL v4 simple_python local probe
  and official category, a tau2 retail smoke task, and API-Bank Level-1 call-track 395/399 samples.
- **Not executed here:** the remaining official BFCL categories, API-Bank's full Docker/gbench run
  (Level-1 upstream ran 395/399 with four Translate dialogues skipped), the full tau2 `text-v1`
  benchmark, MIRACL, CRUD-RAG/CRAG, ALCE, QMSum and MeetingBank. These are recorded under
  `not_included` in the manifest or as environment-dependent notes in the data README.
- **API-Bank prerequisite:** the upstream Level-1 adapter ran without Docker but skipped the four
  Translate dialogues, so coverage is 395/399.
- **τ-bench prerequisite:** the upstream `tau-bench` README marks its old tasks as outdated and
  redirects to τ²/τ³-bench (`tau2-bench`); a single custom tau2 retail task was run as a smoke
  check, but the released `text-v1` benchmark (900 calls) has not been run.

## Interpretation

- The RGB and local BFCL probe results use deterministic prefix samples. Only the official
  `simple_python`, `multiple` and `parallel` categories were run; do not quote the full BFCL suite.
- The local BFCL probe does not run the official `bfcl` package; it sends public questions with
  native tool schemas and compares the returned tool calls with public possible answers.
- Native tool names are sanitized to the provider's allowed character set (for example
  `math.factorial` -> `math_factorial`) and mapped back to the public BFCL names for scoring.
- The RAG result uses the same configured model as the judge. API-Bank and the full tau2 `text-v1`
  benchmark require additional environments and are not represented by these numbers.
- A product test suite passing is not a model capability benchmark.
