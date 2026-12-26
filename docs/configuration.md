# Configuration

Almost everything is configured from **Settings** in the app, by an administrator, and stored in the
local database. Secrets are encrypted at rest. Changes take effect on the next job — there is nothing
to restart.

A handful of values have to be known before the database exists. Those are environment variables, and
all of them are optional.

---

## Settings screen

### LLM provider

| Setting | Default | What it does |
| --- | --- | --- |
| Base URL | empty | Any OpenAI-compatible endpoint. Presets fill this in. |
| API key | empty | Encrypted at rest. Leave blank to keep the saved key; tick **Remove the saved key** to erase it. |
| Model | empty | The exact model id your provider expects. |
| Temperature | `0.2` | Lower produces more consistent minutes. |
| Max output tokens | `4000` | Upper bound on the generated minutes. |
| Request timeout | `300` | Seconds to wait for a single completion. |

Press **Test** to send one tiny request. It uses whatever is currently in the form, so you can verify
a key before saving it.

### Assistant

Project-file search always uses SQLite FTS5 keyword retrieval. Embeddings are optional and are used
as an additional ranking signal when the endpoint is available; if it is disabled or fails, the
Assistant falls back to FTS5.

| Setting | Default | What it does |
| --- | --- | --- |
| Enable semantic search | off | Turns on optional hybrid retrieval. |
| Embedding base URL | empty | OpenAI-compatible `/embeddings` endpoint. Blank reuses the LLM base URL. Use `local://fastembed` for the in-process ONNX model. |
| Embedding API key | empty | Encrypted at rest. Blank reuses the LLM API key. |
| Embedding model | empty | Required when semantic search is on, e.g. `text-embedding-3-small` or `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`. |
| Retrieval candidate pool | `50` | Chunks recalled from keyword and semantic search before fusion/reranking (30–50 recommended). |
| Retrieval rerank keep | `10` | Chunks kept after reranking before source limits and the final cut (8–10 recommended). |
| Expand neighbouring chunks | on | Adds adjacent chunks from the same source for summary, method, reason and comparison questions before reranking. |
| Max chunks per source | `3` | Limits how many chunks one file or meeting may contribute to the final context. |
| Retrieval reranker | `auto` | `auto` uses the cross-encoder endpoint when configured and otherwise preserves RRF order; `lexical` opts into the local reranker; `none` disables reranking. |
| Cross-encoder rerank base URL | empty | Optional OpenAI/Cohere/Jina-compatible `/rerank` endpoint. Use `local://fastembed` for the in-process ONNX cross-encoder. |
| Cross-encoder rerank API key | empty | Encrypted at rest. |
| Cross-encoder rerank model | empty | Required only when a cross-encoder endpoint is configured, e.g. `BAAI/bge-reranker-v2-m3-int8`. |
| Index files in background | off | Sends new/reindexed project files to the Celery worker. Requires a running worker and broker. |

When semantic search is enabled after files were already uploaded, use **Index embeddings** on the
project Files page to backfill existing chunks. Changing the embedding model requires another backfill
or file reindex.

Retrieval always runs FTS5 keyword search and, when enabled, dense embeddings, fuses candidates with
reciprocal-rank fusion, reranks them, applies per-source limits and can expand neighbouring chunks.
The active reranker mode (`cross_encoder` or the deterministic local `lexical` fallback) is recorded
in evaluation metadata.

Local mode uses the `fastembed` package and downloads the selected ONNX model on first use. It
requires no API key but costs CPU/RAM and disk. This deployment currently uses:

```text
embedding_base_url = local://fastembed
embedding_model = sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
rerank_base_url = local://fastembed
rerank_model = BAAI/bge-reranker-v2-m3-int8
```

### RAG_base component migration

The current retrieval layer contains a partial migration from the prior ScholarRAG project:

- configurable weighted RRF: `retrieval_keyword_weight`, `retrieval_sparse_weight`
  and `retrieval_dense_weight` (RAG_base used 0.3 BM25 + 0.3 learned-sparse + 0.4 dense);
- BGE-M3 dense embedding, BGE-M3 learned sparse (`/v1/sparse`) and
  `bge-reranker-base` cross-encoder support through an optional local HTTP model service.

Start the optional model service with an environment that has the model
dependencies installed, and point `RAG_BASE_DIR` at the local model directory:

```powershell
$env:RAG_BASE_DIR = "<path-to-RAG-model-root>"
conda run -n <your-env> python tools/rag_model_service.py --port 8020
```

The service defaults to the models under `RAG_BASE_DIR` (`rag-base` if unset), exposes
`POST /v1/embeddings`, `POST /v1/sparse` and `POST /rerank`, and binds to `127.0.0.1`.
Then set `embedding_base_url=http://127.0.0.1:8020/v1`,
`embedding_model=BAAI/bge-m3`, `rerank_base_url=http://127.0.0.1:8020`,
`rerank_model=BAAI/bge-reranker-base`, enable embeddings and select
`cross_encoder`. Learned sparse is enabled by `retrieval_sparse_enabled=true`;
existing chunks must be backfilled after switching models.

The migration was evaluated on the product baseline release retrieval subset
(30 queries). BGE-M3 dense, learned sparse, the reranker, sparse+keyword and the
three-way RRF did not improve Recall@5/MRR@10 on this corpus, so the default
remains FTS-only. See
`eval/results/rag_base_migration_ablation.json`. The service and settings remain
available for further tuning; multi-granularity chunking, the MoG router and
section-aware expansion are not migrated yet.

### Speech provider

| Setting | Default | What it does |
| --- | --- | --- |
| Active provider | `deepgram` | Only this provider is used. The fields below it change to match. |
| Language | empty | ISO code such as `en` or `hi`. Blank means auto-detect. |
| Speaker diarization | on | Labels who said what. Not available on OpenAI-compatible or local Whisper. |

Each provider then has its own key and model field. See [providers.md](providers.md).

### Processing

| Setting | Default | What it does |
| --- | --- | --- |
| Minutes prompt | see below | The instructions sent to the LLM. Edit it to match how your team writes minutes. |
| Transcript chunk size | `48000` characters | Transcripts longer than this are summarised in parts and merged. Roughly 12,000 tokens. |
| Audio chunk length | `600` seconds | Used when a transcription endpoint has an upload size limit. |
| Job time limit | `10800` seconds | A job running longer than this is marked failed and released. |

The default prompt asks for Summary, Attendees, Key Discussion Points, Decisions Made, Action Items
(as a table) and Next Steps. Rewrite the section headings and the output changes to match — the app
does not depend on any particular structure.

### Storage

| Setting | Default | What it does |
| --- | --- | --- |
| Retention period | `30` days | Recordings are deleted this many days after upload. **Transcripts and minutes are always kept.** |
| Maximum upload size | `2048` MB | Enforced in the browser and again on the server. |
| Keep recording after processing | on | Turn off to delete the recording as soon as the minutes are written. |

Retention is applied by a maintenance job that runs every 15 minutes. Changing the setting affects
recordings uploaded from that point on; existing ones keep the expiry date they were given.

---

## Environment variables

All optional. Copy `.env.example` to `.env` if you want to set any of them.

| Variable | Default | Purpose |
| --- | --- | --- |
| `APP_PORT` | `5000` | Host port published by Docker Compose. |
| `MOM_DATA_DIR` | OS data directory | Where the database, uploads, logs and encryption key live. |
| `UPLOAD_FOLDER` | `<data dir>/uploads` | Put recordings on a different disk from the database. |
| `WITH_LOCAL_WHISPER` | `false` | Build the image with local Whisper included. |
| `EMBEDDING_ENABLED` | `false` | Seed the optional Assistant semantic-search switch. |
| `EMBEDDING_BASE_URL` | empty | Seed the OpenAI-compatible embedding endpoint. |
| `EMBEDDING_API_KEY` | empty | Seed the encrypted embedding API key. |
| `EMBEDDING_MODEL` | empty | Seed the embedding model id. |
| `RERANK_BASE_URL` | empty | Seed the optional cross-encoder `/rerank` endpoint. |
| `RERANK_API_KEY` | empty | Seed the optional reranker API key. |
| `RERANK_MODEL` | empty | Seed the optional reranker model id. |
| `WORKER_CONCURRENCY` | `2` | Meetings processed in parallel by one worker. |
| `FLOWER_PORT` | `5555` | Host port for the optional Celery dashboard. |
| `CELERY_BROKER_URL` | `redis://localhost:6379/0` | Set automatically by Compose. |
| `CELERY_RESULT_BACKEND` | same as broker | Set automatically by Compose. |
| `DATABASE_URL` | SQLite in the data directory | Point at PostgreSQL for a larger deployment. |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR`. |
| `LOG_FORMAT` | `console` | `json` for log shippers. |
| `BEHIND_PROXY` | `false` | Trust `X-Forwarded-*` headers from one proxy. |
| `SESSION_COOKIE_SECURE` | `false` | Set to `true` when serving over HTTPS. |
| `SECRET_KEY` | derived from the local key file | Only needed if several web containers must share sessions. |
| `FLASK_DEBUG` | `false` | Development server with auto-reload. Never use in production. |
| `APP_VERSION` | `3.0.0` | Shown in the sidebar. Handy when you run a fork. |

---

## Data directory

| Platform | Location |
| --- | --- |
| Windows | `%LOCALAPPDATA%\MoM-AI` |
| macOS | `~/Library/Application Support/MoM-AI` |
| Linux | `~/.local/share/MoM-AI` |
| Docker | the `app_data` volume, at `/data` |

```
mom.db                 SQLite database: users, meetings, transcripts, minutes, settings
instance.key           Encrypts stored API keys and signs sessions
uploads/               Uploaded recordings, removed on the retention schedule
logs/app.log           Rotating application log, 10 MB × 5 files
models/                Whisper models, only when using local transcription
```

`instance.key` is the one file you cannot regenerate: without it the stored API keys cannot be
decrypted and you will have to enter them again. Include the whole directory in your backups.
