# Public evaluation data

This directory contains public benchmark data, not a manually labeled project set. The
exact revisions, URLs, licenses and SHA-256 checksums are in [`manifest.json`](manifest.json).

| Benchmark | Local file(s) | Used here |
|---|---|---|
| [RGB](https://github.com/chen700564/RGB) | `rgb/zh_refine.json` (300 JSONL examples) | Chinese end-to-end RAG sample and Chinese retrieval sanity check |
| [BEIR SciFact](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip) | `beir_scifact/scifact/` (5,183 docs, 300 test queries) | Full retrieval evaluation with Recall@k, MRR@10 and nDCG@10 |
| [BFCL v4](https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard) | `bfcl/BFCL_v4_simple_python.json` and possible answers | Local native tool-calling probe; official BFCL runs use external `bfcl-eval` data |
| [API-Bank](https://github.com/AlibabaResearch/DAMO-ConvAI/tree/main/api-bank) | `api_bank/AddAgenda-level-1-*.jsonl` | Two legacy samples retained for reference; current Level-1 evaluator uses an external checkout |

The RGB file is line-delimited JSON, despite its `.json` suffix. Positive and negative
passages, answers and question text come from the benchmark; no project-specific labels
were added.

## Scope notes

- SciFact retrieval uses the **full** corpus and test qrels. RAG and BFCL use a deterministic
  prefix sample; the sample size is recorded in each result file.
- The BFCL probe is **not** the official BFCL AST/evaluator run. It reuses the public questions
  and possible answers with the application's native tool-calling runtime and is reported separately.
- The two local API-Bank samples are legacy reference data. The current API-Bank Level-1 evaluator
  uses an external official API-Bank checkout and is not driven by these two files.
- tau2-bench was run as one custom retail smoke through an external checkout; full `text-v1` is not run.
- MIRACL, CRUD-RAG, CRAG, ALCE, QMSum and MeetingBank are not included in this pass; see
  `not_included` in the manifest.

## Refresh / re-run

Re-download using the URLs in `manifest.json` and verify the checksums, then run the commands
in `eval/README.md`. Never put manually written expected answers into these files.
