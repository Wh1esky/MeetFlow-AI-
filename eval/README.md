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
  `evidence_type`, `query_type`, `difficulty` and `label`. Source keys are
  resolved to real SQLite source/chunk IDs at run time. Task/unanswerable
  questions are excluded from retrieval denominators by `evidence_type` instead
  of being treated as retrieval misses.
- RAG reports retrieval, generation, citations, groups, failures, 95% confidence
  intervals and per-question records separately. Citation Precision/Recall and
  Unsupported Claim Rate replace the old citation-presence-only metric.
- The rule/numeric checker, independent LLM judge (`EVAL_JUDGE_*` variables) and
  human review are separate layers. Unreviewed faithfulness is labelled
  `seeded_pending_human_review`; it is not reported as a human score.
- Agent cases check tool selection, arguments, order, unnecessary calls, tool
  errors, answer facts, citations, proposals, direct-mutation safety and final
  SQLite state. Key stability cases run three times and report mean/std/worst.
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
- `acceptable_citations` feed Citation Source Precision while the required
  `expected_citations` feed Citation Recall; Citation Validity checks that
  cited indexes belong to the current SourceRegistry/project.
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
  and `--report`. The report stays non-reportable until every seeded case is
  reviewed; agreement with judge labels is computed only when both labels exist.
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

### Current product-domain results

The full product retrieval-only baseline was run on 2026-12-23 (no generation):

| Dataset | Questions | Retrieval-evaluated | Source Recall@5 | Source MRR@10 | Source nDCG@10 |
|---|---:|---:|---:|---:|---:|
| baseline | 243 | 193 | 0.850 | 0.696 | 0.745 |
| derived | 60 | 60 | 0.950 | 0.718 | 0.774 |
| wording_holdout | 40 | 40 | 0.800 | 0.611 | 0.680 |

The remaining baseline questions are task/unanswerable cases without knowledge
chunks and are excluded from retrieval metrics, not silently treated as hits.
The low-cost release suite (40 product RAG questions and 40 Agent scenarios) ran
on 2026-12-23 with `deepseek-flash`:

- Product RAG baseline: 40/40 answered; answer accuracy
  100% after the abstention-rule fix; abstention accuracy 100% (2/2); Citation
  Validity 1.0; Citation Precision 0.616; Citation Recall 1.0; Unsupported Claim
  Rate 12.12%. Usage: 109 requests, 527,516 input tokens, 21,257 output tokens,
  548,773 total tokens, 416,865 cache-read tokens; mean latency 3.38 s.
- Agent release suite: 40/40 cases passed; tool-selection accuracy 100%,
  argument accuracy 100%, answer-fact accuracy 100%, no-direct-mutation 100%,
  security violations 0; Citation Validity 1.0, Citation Precision 0.508,
  Citation Recall 1.0, Unsupported Claim Rate 6.31%. Usage: 122 requests,
  529,258 input tokens, 26,984 output tokens, 556,242 total tokens.
- Current full Agent suite: 79 cases / 83 runs, 77/79 cases passed (81/83 runs,
  97.59%); tool-selection 98.46%, argument 100%, answer facts 100%,
  no-direct-mutation 100%, execution errors 0, security violations 0.
- The release gate is `fail` only on Citation Precision (0.616 < 0.80); retrieval
  uses the full retrieval-only baseline (Recall@5 0.850, MRR@10 0.696), and all
  other checks pass.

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

`agent_eval_mock.json` is only a deterministic harness self-test (79/79) and must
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
.\.venv\Scripts\python.exe -m eval.build_product_summary
.\.venv\Scripts\python.exe -m eval.release_gate --thresholds eval\release_gate.json
```

`release_gate.json` thresholds are configurable; missing real reports or pending
human review produce an `incomplete` gate rather than a false pass.

Independent judge configuration:

```powershell
$env:EVAL_JUDGE_BASE_URL = "https://<judge-endpoint>/v1"
$env:EVAL_JUDGE_API_KEY = "<judge-key>"
$env:EVAL_JUDGE_MODEL = "<judge-model>"
```

Without these variables the reports use the deterministic rule/numeric checker
and mark judge mode as `rules_only`. The candidate generation model is never
silently reused as the judge. The human audit files are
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
