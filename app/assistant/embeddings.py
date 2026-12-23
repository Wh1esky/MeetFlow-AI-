"""Optional embedding indexing and semantic search for project knowledge."""
import json
import logging
import math

from app import settings
from app.assistant.models import KnowledgeChunk
from app.extensions import db
from app.providers.llm import embedding_enabled, get_embedding_client

log = logging.getLogger("mom.assistant")


def _config(config: dict | None = None) -> dict:
    return config if isinstance(config, dict) else settings.snapshot()


def _encode(vector: list[float]) -> bytes:
    return json.dumps([float(value) for value in vector], separators=(",", ":")).encode("utf-8")


def embed_chunks(chunks: list[KnowledgeChunk], config: dict | None = None,
                 only_missing: bool = False) -> int:
    """Compute embeddings for chunks when configured. Failures degrade to FTS."""
    targets = [
        chunk for chunk in chunks
        if (not only_missing or not chunk.embedding) and (chunk.text or "").strip()
    ]
    if not targets:
        return 0
    config = _config(config)
    if not embedding_enabled(config):
        return 0
    try:
        client = get_embedding_client(config)
        if client is None:
            return 0
        vectors = client.embed([chunk.text for chunk in targets])
    except Exception:
        log.warning("Embedding indexing failed; chunks remain searchable through FTS5.", exc_info=True)
        return 0
    if len(vectors) != len(targets):
        log.warning("Embedding provider returned an unexpected vector count; keeping FTS5 only.")
        return 0
    model = getattr(client, "model", None) or (config.get("embedding_model") or "").strip()
    for chunk, vector in zip(targets, vectors):
        chunk.embedding = _encode(vector)
        chunk.embedding_model = model
    return len(targets)


def _cosine(left: list[float], right: list[float]) -> float:
    if not left or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if not left_norm or not right_norm:
        return 0.0
    return dot / (left_norm * right_norm)


def backfill_project_embeddings(project_id: int, config: dict | None = None) -> int:
    """Embed existing chunks after semantic search is enabled; safe to call repeatedly."""
    config = _config(config)
    if not embedding_enabled(config):
        return 0
    model = (config.get("embedding_model") or "").strip()
    chunks = (
        KnowledgeChunk.query
        .filter(KnowledgeChunk.project_id == project_id)
        .all()
    )
    targets = [
        chunk for chunk in chunks
        if not chunk.embedding or (model and chunk.embedding_model != model)
    ]
    embedded = embed_chunks(targets, config=config, only_missing=False)
    from app.assistant.sparse import sparse_chunks
    sparse_chunks(chunks, config=config, only_missing=True)
    db.session.commit()
    return embedded


def semantic_search(project_id: int, query: str, limit: int = 6) -> list[KnowledgeChunk]:
    """Rank project chunks by embedding similarity; [] when unavailable."""
    query = (query or "").strip()
    if not query:
        return []
    config = _config()
    if not embedding_enabled(config):
        return []
    try:
        client = get_embedding_client(config)
        if client is None:
            return []
        query_vector = client.embed([query])[0]
    except Exception:
        log.warning("Semantic search unavailable; using FTS5 fallback.", exc_info=True)
        return []
    model = (config.get("embedding_model") or "").strip()
    query = (
        KnowledgeChunk.query
        .filter(KnowledgeChunk.project_id == project_id)
        .filter(KnowledgeChunk.embedding.isnot(None))
    )
    if model:
        query = query.filter(KnowledgeChunk.embedding_model == model)
    chunks = query.limit(5000).all()
    scored = []
    for chunk in chunks:
        vector = chunk.embedding_vector
        if vector is None or len(vector) != len(query_vector):
            continue
        score = _cosine(query_vector, vector)
        scored.append((score, chunk.id, chunk))
    scored.sort(key=lambda item: (item[0], -item[1]), reverse=True)
    return [chunk for _, _, chunk in scored[:limit]]
