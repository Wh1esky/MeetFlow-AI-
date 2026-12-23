"""BEIR SciFact retrieval evaluation using the application's chunker and FTS5 search."""
from __future__ import annotations

import argparse
import json
import math
from datetime import date
from pathlib import Path

from eval.common import (
    PUBLIC_DATA, RESULTS_DIR, bootstrap_eval_app, load_jsonl, relative_data,
    sha256_file, utc_stamp, write_result,
)
from eval.metrics import metric_stats, retrieval_metrics
from eval.schema import payload as schema_payload, validate_payload

DATA_DIR = PUBLIC_DATA / "beir_scifact" / "scifact"
METRICS = ("recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@10")


def _load_qrels(path: Path) -> dict[str, set[str]]:
    qrels: dict[str, set[str]] = {}
    lines = path.read_text(encoding="utf-8").splitlines()
    for line in lines[1:]:
        if not line.strip():
            continue
        query_id, corpus_id, score = line.split("\t")
        if float(score) > 0:
            qrels.setdefault(query_id, set()).add(corpus_id)
    return qrels


def _index_corpus(app, user_id, docs: list[dict]) -> int:
    from app.action_center import Project
    from app.assistant.indexing import ensure_fts_schema
    from app.assistant.models import KnowledgeChunk
    from app.assistant.retrieval import index_chunk_fts
    from app.assistant.text_extract import chunk_source, source_digest
    from app.extensions import db

    with app.app_context():
        project = Project(
            user_id=user_id, name="Eval: BEIR SciFact",
            start_date=date.today(), working_days="1,2,3,4,5",
        )
        db.session.add(project)
        db.session.commit()
        objects = []
        for doc in docs:
            text = (doc.get("title") or "").strip() + "\n\n" + (doc.get("text") or "").strip()
            if not text.strip():
                continue
            chunks = chunk_source("file", text)
            source_hash = source_digest(text)
            source_id = int(doc["_id"])
            for index, (chunk_text, locator) in enumerate(chunks):
                locator = {**(locator or {}), "title": doc.get("title") or ""}
                objects.append(KnowledgeChunk(
                    project_id=project.id,
                    source_type="file",
                    source_id=source_id,
                    chunk_index=index,
                    text=chunk_text,
                    locator_json=json.dumps(locator, ensure_ascii=False),
                    text_hash=source_digest(chunk_text),
                    source_hash=source_hash,
                ))
        db.session.add_all(objects)
        db.session.flush()
        ensure_fts_schema()
        for chunk in objects:
            index_chunk_fts(chunk)
        db.session.commit()
        return project.id


def _metrics_for_query(relevant: set[str], retrieved: list[str], k: int) -> dict:
    retrieved = retrieved[:k]
    hits = [1 if item in relevant else 0 for item in retrieved]
    recall = sum(hits) / len(relevant) if relevant else 0.0
    mrr = 0.0
    for rank, hit in enumerate(hits, start=1):
        if hit:
            mrr = 1.0 / rank
            break
    dcg = sum(hit / math.log2(rank + 1) for rank, hit in enumerate(hits, start=1))
    ideal_hits = sorted((1 if item in relevant else 0 for item in retrieved), reverse=True)
    ideal = sum(hit / math.log2(rank + 1) for rank, hit in enumerate(ideal_hits, start=1))
    ndcg = dcg / ideal if ideal else 0.0
    return {"recall": recall, "mrr": mrr, "ndcg": ndcg}


def run_retrieval_eval(env, limit: int | None = None, top_k: int = 10) -> dict:
    app = env.app
    docs = load_jsonl(DATA_DIR / "corpus.jsonl")
    queries = {row["_id"]: row["text"] for row in load_jsonl(DATA_DIR / "queries.jsonl")}
    qrels = _load_qrels(DATA_DIR / "qrels" / "test.tsv")
    query_ids = [query_id for query_id in qrels if query_id in queries]
    if limit is not None:
        query_ids = query_ids[:limit]
    with app.app_context():
        from app import settings
        from app.assistant.models import KnowledgeChunk
        from app.assistant.retrieval import search_chunks_with_meta

        project_id = _index_corpus(app, env.user_id, docs)
        snapshot = settings.snapshot()
        chunk_count = KnowledgeChunk.query.filter_by(project_id=project_id).count()
        scores = {metric: [] for metric in METRICS}
        records = []
        for query_id in query_ids:
            meta = search_chunks_with_meta(
                project_id, queries[query_id], limit=top_k, query_type=None,
            )
            retrieved = []
            for chunk in meta["chunks"]:
                if str(chunk.source_id) not in retrieved:
                    retrieved.append(str(chunk.source_id))
            relevant = qrels[query_id]
            values = {}
            for k in (1, 5, 10):
                values = _metrics_for_query(relevant, retrieved, k)
                scores[f"recall@{k}"].append(values["recall"])
            scores["mrr@10"].append(_metrics_for_query(relevant, retrieved, 10)["mrr"])
            scores["ndcg@10"].append(_metrics_for_query(relevant, retrieved, 10)["ndcg"])
            records.append({
                "id": query_id,
                "question": queries[query_id],
                "relevant_source_ids": sorted(relevant),
                "retrieved_source_ids": retrieved,
                "retrieved_chunk_ids": [chunk.id for chunk in meta["chunks"]],
                "metrics": _metrics_for_query(relevant, retrieved, top_k),
                "best_rank": next(
                    (
                        rank for rank, source_id in enumerate(retrieved, start=1)
                        if source_id in relevant
                    ),
                    None,
                ),
                "method": {
                    "reranker": meta.get("reranker"),
                    "candidate_k": meta.get("candidate_k"),
                    "rerank_k": meta.get("rerank_k"),
                    "context_expansion": meta.get("context_expansion"),
                    "per_source_limit": meta.get("per_source_limit"),
                    "semantic_candidates": len(meta.get("semantic") or []),
                },
            })
        metrics = {
            metric: round(sum(values) / len(values), 5) if values else 0.0
            for metric, values in scores.items()
        }
        failures = [
            {
                "id": record["id"],
                "question": record["question"],
                "target_sources": record["relevant_source_ids"],
                "best_rank": record["best_rank"],
                "retrieved_sources": record["retrieved_source_ids"],
                "method": record["method"],
            }
            for record in records if record["metrics"]["recall"] < 1.0
        ]
        data = {
            "corpus": relative_data(DATA_DIR / "corpus.jsonl"),
            "queries": relative_data(DATA_DIR / "queries.jsonl"),
            "qrels": relative_data(DATA_DIR / "qrels" / "test.tsv"),
            "corpus_sha256": sha256_file(DATA_DIR / "corpus.jsonl"),
        }
        legacy = {
            "benchmark": "BEIR SciFact",
            "split": "test",
            "metric_definition": {
                "retrieval": "Hybrid FTS5 + optional dense embedding with RRF fusion and reranking; a document counts as retrieved if any of its chunks is returned; duplicate chunks per document are removed",
                "recall@k": "macro recall",
                "mrr@10": "mean reciprocal rank of the first relevant document",
                "ndcg@10": "binary nDCG@10",
            },
            "data": data,
            "corpus_documents": len(docs),
            "queries_evaluated": len(query_ids),
            "chunks_indexed": chunk_count,
            "metrics": metrics,
            "metric_ci95": {
                metric: metric_stats(scores[metric])["ci95"] for metric in METRICS
            },
            "backend": {
                "fts5": True,
                "embedding_enabled": snapshot.get("embedding_enabled", "false"),
                "embedding_model": snapshot.get("embedding_model", ""),
                "reranker": records[-1]["method"]["reranker"] if records else "none",
            },
            "environment": env.metadata,
            "run_at": utc_stamp(),
            "records": records,
            "failure_report": failures[:200],
        }
        retrieval_payload = {
            "metrics": {
                metric: metric_stats(scores[metric]) for metric in METRICS
            },
            "legacy_metrics": metrics,
            "failure_report": failures[:200],
            "evaluated_queries": len(query_ids),
            "chunks_indexed": chunk_count,
            "corpus_documents": len(docs),
            "backend": legacy["backend"],
            "records": records,
        }
        result_payload = schema_payload(
            env,
            mode="retrieval_only",
            dataset={
                "name": "beir_scifact",
                "version": "",
                "split": "test",
                "path": data["corpus"],
                "sha256": data["corpus_sha256"],
                "questions_total": len(qrels),
                "questions_evaluated": len(query_ids),
                "complete_run": limit is None,
                "truncated": limit is not None,
            },
            retrieval=retrieval_payload,
            generation={"status": "not_applicable"},
            citations={"status": "not_applicable"},
            agent={"status": "not_applicable"},
            safety={"status": "not_applicable"},
            failures={"retrieval": failures[:200], "answer": [], "citation": [], "errors": []},
            human_review={"status": "not_applicable"},
            dataset_hashes={
                "corpus.jsonl": data["corpus_sha256"],
                "queries.jsonl": sha256_file(DATA_DIR / "queries.jsonl"),
                "test.tsv": sha256_file(DATA_DIR / "qrels" / "test.tsv"),
            },
        )
        result_payload.update(legacy)
        errors = validate_payload(result_payload)
        if errors:
            raise AssertionError("; ".join(errors))
        return result_payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()
    env = bootstrap_eval_app()
    try:
        with env.app.app_context():
            result = run_retrieval_eval(env, limit=args.limit, top_k=args.top_k)
        write_result("retrieval_scifact.json", result)
        print(json.dumps(result["metrics"], ensure_ascii=False))
    finally:
        env.cleanup()


if __name__ == "__main__":
    main()
