"""Candidate reranking for project knowledge retrieval.

The cross-encoder path talks to an optional OpenAI/Cohere/Jina-style ``/rerank``
endpoint. When no endpoint is configured (or the call fails), a deterministic
lexical reranker is used so retrieval still improves without an external model.
The active mode is reported in evaluation metadata rather than hidden.
"""
from __future__ import annotations

import json
import logging
import math
import re
import threading
import urllib.error
import urllib.request

from app.assistant.models import KnowledgeChunk

log = logging.getLogger("mom.assistant")

_USAGE_LOCK = threading.Lock()
_USAGE = {
    "requests": 0, "input_tokens": 0, "output_tokens": 0,
    "total_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0,
}
_LOCAL_LOCK = threading.Lock()
_LOCAL_ENCODERS: dict[str, object] = {}


def reset_usage() -> None:
    with _USAGE_LOCK:
        for key in _USAGE:
            _USAGE[key] = 0


def get_usage() -> dict:
    with _USAGE_LOCK:
        return dict(_USAGE)


def _record_usage(body: dict) -> None:
    usage = body.get("usage") if isinstance(body, dict) else None
    with _USAGE_LOCK:
        _USAGE["requests"] += 1
        if isinstance(usage, dict):
            _USAGE["input_tokens"] += int(usage.get("input_tokens", 0) or 0)
            _USAGE["output_tokens"] += int(usage.get("output_tokens", 0) or 0)
            _USAGE["total_tokens"] += int(usage.get("total_tokens", 0) or 0)
            _USAGE["cache_read_tokens"] += int(usage.get("cache_read_tokens", 0) or 0)
            _USAGE["cache_write_tokens"] += int(usage.get("cache_write_tokens", 0) or 0)


def _record_request() -> None:
    with _USAGE_LOCK:
        _USAGE["requests"] += 1


def _local_rerank(query: str, chunks: list[KnowledgeChunk], model: str, limit: int) -> list[int]:
    with _LOCAL_LOCK:
        encoder = _LOCAL_ENCODERS.get(model)
        if encoder is None:
            try:
                from fastembed.rerank.cross_encoder import TextCrossEncoder
            except ImportError as exc:
                raise RuntimeError(
                    "Local reranking requires the optional fastembed package."
                ) from exc
            encoder = TextCrossEncoder(model_name=model)
            _LOCAL_ENCODERS[model] = encoder
    scores = list(encoder.rerank(
        query, [chunk.text or "" for chunk in chunks],
    ))
    _record_request()
    order = sorted(
        range(len(chunks)),
        key=lambda index: (scores[index], -chunks[index].id),
        reverse=True,
    )
    return order[:limit]

_ENGLISH_RE = re.compile(r"[a-z0-9_]{2,}")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")


def _tokens(text: str) -> list[str]:
    text = (text or "").lower()
    result = _ENGLISH_RE.findall(text)
    for run in _CJK_RE.findall(text):
        if len(run) >= 2:
            result.extend(run[index:index + 2] for index in range(len(run) - 1))
    return result


def _lexical_score(query: str, text: str) -> float:
    query_tokens = set(_tokens(query))
    if not query_tokens:
        return 0.0
    text_tokens = _tokens(text)
    counts: dict[str, int] = {}
    for token in text_tokens:
        counts[token] = counts.get(token, 0) + 1
    matched = sum(1 for token in query_tokens if token in counts)
    coverage = matched / len(query_tokens)
    tf = sum(min(counts.get(token, 0), 3) for token in query_tokens) / len(query_tokens)
    normalised_query = " ".join((query or "").lower().split())
    phrase = 1.0 if normalised_query and normalised_query in " ".join((text or "").lower().split()) else 0.0
    # Favour concise chunks slightly when coverage and term frequency tie.
    length_penalty = 1.0 / (1.0 + math.log1p(max(len(text_tokens), 1) / 180.0))
    return 0.60 * coverage + 0.25 * min(tf, 1.0) + 0.15 * phrase


def _lexical_rerank(query: str, chunks: list[KnowledgeChunk], limit: int) -> list[KnowledgeChunk]:
    scored = [
        (_lexical_score(query, chunk.text or ""), -chunk.id, chunk)
        for chunk in chunks
    ]
    scored.sort(reverse=True)
    return [chunk for _, _, chunk in scored[:limit]]


def _http_rerank(
    *, base_url: str, api_key: str, model: str, query: str,
    documents: list[str], top_n: int, timeout: int,
) -> list[int] | None:
    url = base_url.rstrip("/")
    if not url.endswith("/rerank"):
        url += "/rerank"
    payload = {
        "model": model,
        "query": query,
        "documents": documents,
        "top_n": top_n,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        # Some deployments accept the Cohere field name `texts` instead of
        # `documents`; retry once with that shape.
        if exc.code not in (400, 422):
            raise
        payload["texts"] = payload.pop("documents")
        request = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST",
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    _record_usage(body)
    rows = body.get("results") or body.get("data") or []
    order: list[int] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        index = row.get("index")
        if index is None:
            continue
        try:
            order.append(int(index))
        except (TypeError, ValueError):
            continue
    return order


def rerank_chunks(
    query: str,
    chunks: list[KnowledgeChunk],
    config: dict | None = None,
    limit: int | None = None,
) -> tuple[list[KnowledgeChunk], str]:
    """Return reranked chunks and the mode name used (``cross_encoder``/``lexical``)."""
    if not chunks:
        return [], "none"
    config = config or {}
    limit = max(1, min(int(limit or len(chunks)), len(chunks)))
    requested = (config.get("retrieval_reranker") or "auto").strip().lower()
    if requested == "none":
        return chunks[:limit], "none"
    model = (config.get("rerank_model") or "").strip()
    base_url = (config.get("rerank_base_url") or "").strip()
    if requested in {"auto", "cross_encoder"} and model and base_url:
        try:
            if base_url.startswith("local://"):
                order = _local_rerank(query, chunks, model, limit)
                if order:
                    return [chunks[index] for index in order], "cross_encoder"
            else:
                order = _http_rerank(
                    base_url=base_url,
                    api_key=(config.get("rerank_api_key") or "").strip(),
                    model=model,
                    query=query,
                    documents=[chunk.text or "" for chunk in chunks],
                    top_n=limit,
                    timeout=int(config.get("llm_timeout_seconds") or 120),
                )
            if order:
                seen: set[int] = set()
                ranked = []
                for index in order:
                    if index < 0 or index >= len(chunks) or index in seen:
                        continue
                    seen.add(index)
                    ranked.append(chunks[index])
                if ranked:
                    return ranked[:limit], "cross_encoder"
        except Exception:
            log.warning(
                "Cross-encoder rerank failed; preserving the fused RRF order.", exc_info=True,
            )
    if requested == "lexical":
        return _lexical_rerank(query, chunks, limit), "lexical"
    # auto without a configured endpoint, or a failed cross-encoder call:
    # preserve the RRF order rather than applying a lexical reranker that can
    # lower recall on domain corpora.
    return chunks[:limit], "none"
