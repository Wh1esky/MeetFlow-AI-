"""Keyword and SQLite FTS5 retrieval for project knowledge chunks."""
import json
import re
from collections import Counter

from sqlalchemy import text

from app.extensions import db
from app.assistant.models import KnowledgeChunk

_ENGLISH_RE = re.compile(r"[a-z0-9_]{2,}")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_FTS_TABLE = "knowledge_chunk_fts"
_FTS_STATE: dict[str, bool] = {}
_ENGLISH_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "how", "in", "is", "it", "of", "on", "or", "that", "the", "this",
    "to", "was", "what", "when", "where", "which", "who", "why", "with",
    "does", "do", "did", "mention", "mentioned", "say", "says", "about",
})


def _words(text: str) -> list[str]:
    text = (text or "").lower()
    tokens = _ENGLISH_RE.findall(text)
    for run in _CJK_RE.findall(text):
        if len(run) >= 2:
            tokens.extend(run[index:index + 2] for index in range(len(run) - 1))
    return tokens


def _query_tokens(query: str) -> list[str]:
    seen: set[str] = set()
    result = []
    for token in _words(query):
        if token in _ENGLISH_STOPWORDS:
            continue
        if token not in seen:
            seen.add(token)
            result.append(token)
    return result[:24]


def ensure_fts_schema() -> bool:
    if db.engine.dialect.name != "sqlite":
        return False
    key = str(db.engine.url)
    if key in _FTS_STATE:
        return _FTS_STATE[key]
    try:
        with db.engine.begin() as connection:
            connection.execute(text(
                "CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_chunk_fts "
                "USING fts5(tokens, chunk_id UNINDEXED, project_id UNINDEXED, tokenize='unicode61')"
            ))
        _FTS_STATE[key] = True
    except Exception:
        _FTS_STATE[key] = False
    return _FTS_STATE[key]


def _ensure_fts_table() -> bool:
    return ensure_fts_schema()


def _fts_match(project_id: int, query: str, mode: str = "or") -> str | None:
    tokens = _query_tokens(query)
    if not tokens:
        return None
    joiner = " AND " if mode == "and" else " OR "
    parts = joiner.join(f'"{token}"' for token in tokens)
    return f'"project{project_id}" AND ({parts})'


def _chunk_title(chunk: KnowledgeChunk) -> str:
    locator = chunk.locator
    title = str(locator.get("title") or locator.get("heading") or "").strip()
    if title:
        return title
    try:
        if chunk.file is not None:
            return chunk.file.filename or ""
    except Exception:
        pass
    try:
        if chunk.meeting is not None:
            return chunk.meeting.title or ""
    except Exception:
        pass
    return ""


def index_chunk_fts(chunk: KnowledgeChunk) -> None:
    if not _ensure_fts_table():
        return
    text_tokens = _words(chunk.text)
    if not text_tokens:
        return
    # Keep repeated tokens: FTS5 BM25 needs term frequency information.
    # The source title is repeated to give it a modest field weight.
    title_tokens = _words(_chunk_title(chunk))
    tokens = [f"project{chunk.project_id}", *(title_tokens * 2), *text_tokens]
    try:
        with db.session.begin_nested():
            db.session.execute(
                text(f"DELETE FROM {_FTS_TABLE} WHERE rowid = :rowid"),
                {"rowid": chunk.id},
            )
            db.session.execute(
                text(
                    f"INSERT INTO {_FTS_TABLE}(rowid, tokens, chunk_id, project_id) "
                    "VALUES (:rowid, :tokens, :chunk_id, :project_id)"
                ),
                {
                    "rowid": chunk.id,
                    "tokens": " ".join(tokens),
                    "chunk_id": chunk.id,
                    "project_id": chunk.project_id,
                },
            )
    except Exception:
        # The retrieval service falls back to scanning chunks when FTS is
        # unavailable; indexing the source itself must not fail for that reason.
        pass


def delete_chunks_fts(chunk_ids: list[int]) -> None:
    if not chunk_ids or not _ensure_fts_table():
        return
    try:
        with db.session.begin_nested():
            for chunk_id in chunk_ids:
                db.session.execute(
                    text(f"DELETE FROM {_FTS_TABLE} WHERE rowid = :rowid"),
                    {"rowid": chunk_id},
                )
    except Exception:
        pass


def _fts_search(project_id: int, query: str, limit: int, mode: str = "or") -> list[KnowledgeChunk]:
    match = _fts_match(project_id, query, mode=mode)
    if not match or not _ensure_fts_table():
        return []
    try:
        with db.engine.connect() as connection:
            rows = connection.execute(
                text(
                    f"SELECT chunk_id FROM {_FTS_TABLE} "
                    f"WHERE {_FTS_TABLE} MATCH :match ORDER BY bm25({_FTS_TABLE}) LIMIT :limit"
                ),
                {"match": match, "limit": limit * 4},
            ).fetchall()
    except Exception:
        return []
    ordered_ids = [row[0] for row in rows]
    if not ordered_ids:
        return []
    chunks = KnowledgeChunk.query.filter(
        KnowledgeChunk.id.in_(ordered_ids),
        KnowledgeChunk.project_id == project_id,
    ).all()
    by_id = {chunk.id: chunk for chunk in chunks}
    return [by_id[chunk_id] for chunk_id in ordered_ids if chunk_id in by_id][:limit]


def _fallback_search(project_id: int, query: str, limit: int) -> list[KnowledgeChunk]:
    chunks = (
        KnowledgeChunk.query
        .filter_by(project_id=project_id)
        .order_by(KnowledgeChunk.id)
        .limit(5000)
        .all()
    )
    query_tokens = set(_query_tokens(query))
    normalised_query = " ".join((query or "").lower().split())
    scored: list[tuple[float, int, KnowledgeChunk]] = []
    for chunk in chunks:
        chunk_tokens = set(_words(chunk.text))
        score = sum(2 if len(token) > 2 else 1 for token in query_tokens if token in chunk_tokens)
        if normalised_query and normalised_query in " ".join((chunk.text or "").lower().split()):
            score += 6
        if score:
            scored.append((score, -chunk.id, chunk))
    scored.sort(reverse=True)
    return [chunk for _, _, chunk in scored[:limit]]


def _fuse(keyword: list[KnowledgeChunk], semantic: list[KnowledgeChunk],
          limit: int, *, keyword_weight: float = 1.0,
          dense_weight: float = 1.0, sparse: list[KnowledgeChunk] | None = None,
          sparse_weight: float = 0.0) -> list[KnowledgeChunk]:
    """Weighted RRF over keyword, learned-sparse and dense routes."""
    scores: dict[int, float] = {}
    order: list[int] = []
    by_id: dict[int, KnowledgeChunk] = {}
    for rank, chunk in enumerate(keyword, start=1):
        scores[chunk.id] = scores.get(chunk.id, 0.0) + keyword_weight / (60 + rank)
        if chunk.id not in by_id:
            order.append(chunk.id)
        by_id[chunk.id] = chunk
    for rank, chunk in enumerate(semantic, start=1):
        scores[chunk.id] = scores.get(chunk.id, 0.0) + dense_weight / (60 + rank)
        if chunk.id not in by_id:
            order.append(chunk.id)
        by_id[chunk.id] = chunk
    for rank, chunk in enumerate(sparse or [], start=1):
        scores[chunk.id] = scores.get(chunk.id, 0.0) + sparse_weight / (60 + rank)
        if chunk.id not in by_id:
            order.append(chunk.id)
        by_id[chunk.id] = chunk
    order.sort(key=lambda chunk_id: (scores[chunk_id], -chunk_id), reverse=True)
    return [by_id[chunk_id] for chunk_id in order[:limit]]


def _config_int(config: dict, key: str, default: int, low: int, high: int) -> int:
    try:
        value = int(float(config.get(key) or default))
    except (TypeError, ValueError):
        value = default
    return max(low, min(value, high))


def _config_float(config: dict, key: str, default: float) -> float:
    try:
        raw = config.get(key)
        value = float(default if raw in (None, "") else raw)
    except (TypeError, ValueError):
        value = default
    return max(0.0, min(value, 2.0))


def _needs_context_expansion(query: str, query_type: str | None = None) -> bool:
    kind = (query_type or "").strip().lower()
    if kind in {"summary", "cross_meeting_summary", "method", "reason", "reason_analysis", "comparison"}:
        return True
    if kind in {"fact_lookup", "meeting_trace", "task_query", "owner_query", "date_query"}:
        return False
    text = (query or "").lower()
    markers = (
        "why", "how ", "how?", "reason", "summar", "overview", "compare", "comparison",
        "difference", "method", "explain",
        "为什么", "原因", "如何", "怎么", "方法", "总结", "概览", "比较", "对比", "差异",
    )
    return any(marker in text for marker in markers)


def _source_key(chunk: KnowledgeChunk) -> tuple[str, int]:
    return (chunk.source_type or "", int(chunk.source_id))


def _expand_context(
    project_id: int, chunks: list[KnowledgeChunk], limit: int,
) -> list[KnowledgeChunk]:
    """Add neighbouring chunks from the top few sources before reranking."""
    if not chunks:
        return []
    selected = chunks[:limit]
    ids = {chunk.id for chunk in selected}
    result = list(selected)
    for chunk in selected[:5]:
        neighbours = (
            KnowledgeChunk.query
            .filter_by(
                project_id=project_id,
                source_type=chunk.source_type,
                source_id=chunk.source_id,
            )
            .filter(KnowledgeChunk.chunk_index.in_(
                [chunk.chunk_index - 1, chunk.chunk_index + 1],
            ))
            .order_by(KnowledgeChunk.chunk_index)
            .all()
        )
        for neighbour in neighbours:
            if neighbour.id in ids or neighbour.chunk_index < 0:
                continue
            ids.add(neighbour.id)
            result.append(neighbour)
            if len(result) >= limit:
                return result
    return result


def _limit_per_source(chunks: list[KnowledgeChunk], per_source: int) -> list[KnowledgeChunk]:
    counts: dict[tuple[str, int], int] = {}
    result = []
    for chunk in chunks:
        key = _source_key(chunk)
        if counts.get(key, 0) >= per_source:
            continue
        counts[key] = counts.get(key, 0) + 1
        result.append(chunk)
    return result


def search_chunks_with_meta(
    project_id: int,
    query: str,
    limit: int = 6,
    query_type: str | None = None,
) -> dict:
    """Run FTS + dense RRF + rerank + expansion and return diagnostics."""
    query = (query or "").strip()
    if not query:
        return {
            "chunks": [], "keyword": [], "semantic": [], "sparse": [], "fused": [], "reranked": [],
            "reranker": "none", "candidate_k": 0, "rerank_k": 0,
            "per_source_limit": 0, "context_expansion": False,
        }
    from app import settings

    config = settings.snapshot()
    final_limit = max(1, min(int(limit or 6), 20))
    candidate_k = _config_int(config, "retrieval_candidate_k", 50, 10, 100)
    rerank_k = _config_int(config, "retrieval_rerank_k", 10, 1, 50)
    per_source_limit = _config_int(config, "retrieval_per_source_limit", 3, 1, 50)
    keyword_weight = _config_float(config, "retrieval_keyword_weight", 0.3)
    dense_weight = _config_float(config, "retrieval_dense_weight", 0.4)
    sparse_weight = _config_float(config, "retrieval_sparse_weight", 0.3)
    expansion_enabled = str(
        config.get("retrieval_context_expansion", "true")
    ).strip().lower() in {"1", "true", "yes", "on"}

    keyword: list[KnowledgeChunk] = _fts_search(project_id, query, candidate_k, mode="and")
    if len(keyword) < candidate_k:
        relaxed = _fts_search(project_id, query, candidate_k, mode="or")
        seen = {chunk.id for chunk in keyword}
        for chunk in relaxed:
            if chunk.id not in seen:
                keyword.append(chunk)
                seen.add(chunk.id)
            if len(keyword) >= candidate_k:
                break
    if not keyword:
        keyword = _fallback_search(project_id, query, candidate_k)

    semantic: list[KnowledgeChunk] = []
    try:
        from app.assistant.embeddings import semantic_search
        semantic = semantic_search(project_id, query, limit=candidate_k)
    except Exception:
        semantic = []

    sparse: list[KnowledgeChunk] = []
    try:
        from app.assistant.sparse import sparse_search
        sparse = sparse_search(project_id, query, limit=candidate_k)
    except Exception:
        sparse = []

    fused = (
        _fuse(
            keyword, semantic, candidate_k,
            keyword_weight=keyword_weight, dense_weight=dense_weight,
            sparse=sparse, sparse_weight=sparse_weight,
        ) if (semantic or sparse) else keyword[:candidate_k]
    )
    expanded = bool(
        expansion_enabled and _needs_context_expansion(query, query_type) and fused
    )
    if expanded:
        fused = _expand_context(project_id, fused, min(candidate_k, len(fused) + 12))
    from app.assistant.rerank import rerank_chunks

    reranked, reranker_mode = rerank_chunks(query, fused, config=config, limit=rerank_k)
    final = _limit_per_source(reranked, per_source_limit)[:min(final_limit, rerank_k)]
    return {
        "chunks": final,
        "keyword": keyword,
        "semantic": semantic,
        "sparse": sparse,
        "fused": fused,
        "reranked": reranked,
        "reranker": reranker_mode,
        "candidate_k": candidate_k,
        "rerank_k": rerank_k,
        "per_source_limit": per_source_limit,
        "context_expansion": expanded,
        "keyword_weight": keyword_weight,
        "dense_weight": dense_weight,
        "sparse_weight": sparse_weight,
        "query_type": query_type,
    }


def search_chunks(
    project_id: int, query: str, limit: int = 6, query_type: str | None = None,
) -> list[KnowledgeChunk]:
    return search_chunks_with_meta(
        project_id, query, limit=limit, query_type=query_type,
    )["chunks"]
