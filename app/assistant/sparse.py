"""Optional BGE-M3 learned-sparse retrieval for project knowledge."""
from __future__ import annotations

import json
import logging
import urllib.request

from app import settings
from app.assistant.models import KnowledgeChunk
from app.extensions import db

log = logging.getLogger("mom.assistant")


def _enabled(value) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def sparse_enabled(config: dict | None = None) -> bool:
    config = config if isinstance(config, dict) else settings.snapshot()
    return bool(
        _enabled(config.get("embedding_enabled"))
        and _enabled(config.get("retrieval_sparse_enabled"))
        and (config.get("embedding_model") or "").strip()
        and _endpoint(config) is not None
    )


def _endpoint(config: dict) -> str | None:
    base = (
        (config.get("embedding_base_url") or "").strip()
        or (config.get("llm_base_url") or "").strip()
    )
    if not base or base.startswith("local://"):
        return None
    base = base.rstrip("/")
    return f"{base}/sparse" if base.endswith("/v1") else f"{base}/v1/sparse"


def _request_weights(texts: list[str], config: dict) -> list[dict] | None:
    endpoint = _endpoint(config)
    if endpoint is None:
        return None
    payload = {
        "model": (config.get("embedding_model") or "").strip(),
        "input": texts,
    }
    headers = {"Content-Type": "application/json"}
    api_key = (
        (config.get("embedding_api_key") or "").strip()
        or (config.get("llm_api_key") or "").strip()
    )
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        request = urllib.request.Request(
            endpoint, data=json.dumps(payload).encode("utf-8"),
            headers=headers, method="POST",
        )
        with urllib.request.urlopen(
            request, timeout=int(float(config.get("llm_timeout_seconds") or 120)),
        ) as response:
            body = json.loads(response.read().decode("utf-8"))
        rows = body.get("data") or []
        if len(rows) != len(texts):
            log.warning("Sparse provider returned an unexpected vector count; keeping FTS/dense retrieval.")
            return None
        rows = sorted(rows, key=lambda row: int(row.get("index", 0)))
        return [
            {str(token): float(weight) for token, weight in (row.get("weights") or {}).items()}
            for row in rows
        ]
    except Exception:
        log.warning("Sparse retrieval unavailable; keeping FTS/dense fallback.", exc_info=True)
        return None


def sparse_chunks(chunks: list[KnowledgeChunk], config: dict | None = None,
                  only_missing: bool = False) -> int:
    """Compute and store BGE-M3 lexical weights on chunks."""
    config = config if isinstance(config, dict) else settings.snapshot()
    if not sparse_enabled(config):
        return 0
    model = (config.get("embedding_model") or "").strip()
    targets = [
        chunk for chunk in chunks
        if (chunk.text or "").strip()
        and (not only_missing or not chunk.sparse or chunk.sparse_model != model)
    ]
    if not targets:
        return 0
    weights = _request_weights([chunk.text for chunk in targets], config)
    if weights is None or len(weights) != len(targets):
        return 0
    for chunk, value in zip(targets, weights):
        chunk.sparse = json.dumps(value, separators=(",", ":"), ensure_ascii=False)
        chunk.sparse_model = model
    return len(targets)


def backfill_project_sparse(project_id: int, config: dict | None = None) -> int:
    config = config if isinstance(config, dict) else settings.snapshot()
    if not sparse_enabled(config):
        return 0
    model = (config.get("embedding_model") or "").strip()
    chunks = (
        KnowledgeChunk.query
        .filter(KnowledgeChunk.project_id == project_id)
        .all()
    )
    targets = [
        chunk for chunk in chunks
        if not chunk.sparse or (model and chunk.sparse_model != model)
    ]
    updated = sparse_chunks(targets, config=config, only_missing=False)
    db.session.commit()
    return updated


def sparse_search(project_id: int, query: str, limit: int = 6) -> list[KnowledgeChunk]:
    """Rank chunks by BGE-M3 lexical-weight dot product."""
    query = (query or "").strip()
    if not query:
        return []
    config = settings.snapshot()
    if not sparse_enabled(config):
        return []
    query_weights = _request_weights([query], config)
    if not query_weights:
        return []
    query_weights = query_weights[0]
    if not query_weights:
        return []
    model = (config.get("embedding_model") or "").strip()
    chunks = (
        KnowledgeChunk.query
        .filter(KnowledgeChunk.project_id == project_id)
        .filter(KnowledgeChunk.sparse.isnot(None))
        .filter(KnowledgeChunk.sparse_model == model)
        .limit(5000)
        .all()
    )
    scored = []
    for chunk in chunks:
        try:
            document_weights = json.loads(chunk.sparse or "{}")
        except (TypeError, ValueError):
            continue
        if not document_weights:
            continue
        if len(query_weights) <= len(document_weights):
            score = sum(
                weight * document_weights.get(token, 0.0)
                for token, weight in query_weights.items()
            )
        else:
            score = sum(
                weight * query_weights.get(token, 0.0)
                for token, weight in document_weights.items()
            )
        if score > 0:
            scored.append((score, -chunk.id, chunk))
    scored.sort(reverse=True)
    return [chunk for _, _, chunk in scored[:limit]]
