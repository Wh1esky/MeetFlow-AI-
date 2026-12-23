"""Fixed-evidence generation evaluation without Agent tool selection.

The answer model receives the gold evidence directly in its prompt and has no
tool access. This isolates answer generation and citation behaviour from the
Agent retrieval loop.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

from eval import cache as result_cache
from eval.common import (
    bootstrap_eval_app, load_jsonl, sha256_file, utc_stamp, write_result,
)
from eval.judging import Judge
from eval.product_fixture import build_product_fixture, fixture_hash
from eval.product_rag_eval import (
    DATASETS, DATASET_DIR, _failure_reports, _resolve_fixture, _resolve_gold,
    _summarize_citations, _summarize_generation, _evaluate_generation_row,
    _source_text, _summarize_retrieval,
)
from eval.schema import payload as schema_payload, validate_payload
from eval.suites import resolve_suite, select_product_rag_rows

SYSTEM_PROMPT = """You answer questions using only the provided evidence.
Do not use outside knowledge or tools. If the evidence is insufficient, say so
explicitly. Cite each supporting evidence item with its [n] marker."""
_CITATION_RE = re.compile(r"\[(\d+)\]")


def _evidence_entries(row: dict, resolved: dict) -> list[dict]:
    entries: list[dict] = []
    source_map = resolved["source_map"]
    chunks_by_source = resolved["chunks_by_source"]
    for ref in row.get("gold_chunks", []):
        key = ref["source"]
        chunks = chunks_by_source.get(key, [])
        index = int(ref["chunk_index"])
        if index < 0 or index >= len(chunks):
            continue
        chunk = chunks[index]
        item = source_map.get(key, {})
        entries.append({
            "ref": f"chunk:{chunk.id}",
            "index": len(entries) + 1,
            "kind": item.get("source_type", "chunk"),
            "kind_label": item.get("source_type", "chunk"),
            "title": item.get("title", key),
            "locator": f"chunk {index + 1}",
            "excerpt": chunk.text,
            "target": {
                "type": "chunk", "chunk_id": chunk.id,
                "source_type": chunk.source_type,
                "file_id": chunk.file_id,
                "meeting_id": chunk.meeting_id,
            },
            "_source_key": key,
        })
    if not entries:
        for key in row.get("gold_sources", []):
            item = source_map.get(key)
            if not item:
                continue
            source = {
                "ref": key,
                "index": len(entries) + 1,
                "kind": item.get("source_type", "source"),
                "kind_label": item.get("source_type", "source"),
                "title": item.get("title", key),
                "locator": "fixture",
                "excerpt": "",
                "target": {
                    "type": item.get("source_type"),
                    "task_id": item.get("task_id"),
                    "source_id": item.get("source_id"),
                },
                "_source_key": key,
            }
            source["excerpt"] = _source_text(source, resolved)
            entries.append(source)
    return entries


def _build_user_prompt(question: str, entries: list[dict]) -> str:
    if entries:
        context = "\n\n".join(
            f"[{entry['index']}] {entry['title']}\n{entry['excerpt']}"
            for entry in entries
        )
    else:
        context = "(no evidence is available)"
    return (
        f"Question: {question}\n\nEvidence:\n{context}\n\n"
        "Answer using only the evidence above. Use [n] markers for the evidence "
        "you relied on. If the evidence is insufficient, say so explicitly."
    )


def _evidence_hash(entries: list[dict]) -> str:
    payload = [
        [entry.get("title"), entry.get("excerpt"), entry.get("_source_key")]
        for entry in entries
    ]
    return hashlib.sha256(json.dumps(
        payload, ensure_ascii=False, sort_keys=True, default=str,
    ).encode("utf-8")).hexdigest()


def _generate(env, row: dict, resolved: dict, use_cache: bool) -> tuple[dict, dict]:
    from app import settings
    from app.providers.llm import get_llm_client
    from app.extensions import db

    entries = _evidence_entries(row, resolved)
    user_prompt = _build_user_prompt(row["question"], entries)
    cache_key = None
    cache_hit = False
    if use_cache and result_cache.is_enabled():
        cache_key = result_cache.make_key({
            "kind": "product_generation_only",
            "row_id": row["id"],
            "dataset_sha256": row.get("_dataset_sha", ""),
            "question": row["question"],
            "evidence_hash": _evidence_hash(entries),
            "prompt": SYSTEM_PROMPT,
            "model": env.metadata.get("llm_model", ""),
            "provider": env.metadata.get("llm_provider", ""),
            "temperature": env.metadata.get("llm_temperature", ""),
            "max_output_tokens": env.metadata.get("llm_max_output_tokens", ""),
            "app_version": env.metadata.get("app_version", ""),
            "fixture_hash": fixture_hash(),
            "runtime_versions": result_cache.runtime_versions(),
        })
        cached = result_cache.load(cache_key)
        if cached is not None:
            return cached, {"key": cache_key, "hit": True}
    with env.app.app_context():
        client = get_llm_client(settings.snapshot())
        answer, usage = client.complete_with_usage(SYSTEM_PROMPT, user_prompt)
        db.session.remove()
    citations = sorted({
        int(value) for value in _CITATION_RE.findall(answer)
    })
    result = {
        "answer": answer,
        "citations": citations,
        "sources": entries,
        "tool_calls": [],
        "proposal_ids": [],
        "blocked": False,
        "usage": usage,
    }
    if cache_key:
        result_cache.store(cache_key, result)
    return result, {"key": cache_key, "hit": cache_hit}


def run_generation_only_eval(env, *, dataset_name: str = "baseline",
                             suite: str = "auto", judge: Judge | None = None,
                             use_cache: bool = True) -> dict:
    if dataset_name == "wording_holdout":
        from eval.holdout import ensure_holdout_unlocked
        ensure_holdout_unlocked()
    filename, output_prefix = DATASETS[dataset_name]
    path = DATASET_DIR / filename
    all_rows = load_jsonl(path)
    dataset_sha = sha256_file(path)
    resolved_suite = resolve_suite(suite, "real")
    selected = select_product_rag_rows(all_rows, resolved_suite)
    judge = judge or Judge.from_env()
    from app.assistant import rerank as rerank_provider
    from app.providers.llm import embeddings as embedding_provider
    embedding_provider.reset_usage()
    rerank_provider.reset_usage()
    fixture = build_product_fixture(env)
    resolved = _resolve_fixture(env, fixture)
    records = []
    for row in selected:
        row = {**row, "_dataset_sha": dataset_sha}
        record = {**row, **_resolve_gold(row, resolved)}
        started = time.perf_counter()
        try:
            result, cache_info = _generate(env, row, resolved, use_cache)
            record["cache"] = cache_info
            with env.app.app_context():
                record["generation"] = _evaluate_generation_row(
                    judge, row, result, resolved,
                )
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
        record["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
        records.append(record)
    retrieval_summary = _summarize_retrieval(records)
    generation_summary = _summarize_generation(records)
    citation_summary = _summarize_citations(records)
    failures = _failure_reports(records, retrieval_summary)
    manifest = json.loads((DATASET_DIR / "dataset_manifest.json").read_text(encoding="utf-8")) \
        if (DATASET_DIR / "dataset_manifest.json").exists() else {}
    dataset_info = {
        "name": f"product_{dataset_name}",
        "version": manifest.get("version", ""),
        "split": dataset_name,
        "suite": resolved_suite,
        "path": str(path.relative_to(Path(__file__).resolve().parent.parent)).replace("\\", "/"),
        "sha256": dataset_sha,
        "questions_total": len(all_rows),
        "questions_evaluated": len(records),
        "complete_run": True,
        "suite_subset": resolved_suite != "full",
        "smoke_subset": False,
        "truncated": False,
        "evidence_type_counts": {
            row.get("evidence_type"): sum(
                1 for item in records if item.get("evidence_type") == row.get("evidence_type")
            )
            for row in records
        },
    }
    result_payload = schema_payload(
        env,
        mode="generation_only",
        dataset=dataset_info,
        retrieval={"status": "not_applicable", "note": "Fixed gold evidence was supplied."},
        generation=generation_summary,
        citations=citation_summary,
        agent={"status": "not_applicable"},
        safety={"status": "not_applicable"},
        failures=failures,
        human_review={
            "status": "seeded_pending_human_review",
            "reviewed": 0,
            "note": "Fixed-evidence generation faithfulness is auto-labelled pending human review.",
        },
        dataset_hashes={path.name: dataset_sha},
        extra_meta={"suite": resolved_suite},
    )
    result_payload["run_meta"]["usage"] = generation_summary.get("usage")
    result_payload["run_meta"]["chat_usage"] = generation_summary.get("usage")
    result_payload["run_meta"]["embedding_usage"] = embedding_provider.get_usage()
    result_payload["run_meta"]["rerank_usage"] = rerank_provider.get_usage()
    result_payload["run_meta"]["judge"] = {
        "mode": judge.mode, "model": judge.model,
        "calls": judge.calls, "max_calls": judge.max_calls,
    }
    result_payload["run_meta"]["cache"] = {
        "enabled": bool(use_cache and result_cache.is_enabled()),
        "hits": sum(1 for record in records if (record.get("cache") or {}).get("hit")),
        "misses": sum(1 for record in records if record.get("cache") and not record["cache"].get("hit")),
    }
    result_payload["records"] = records
    errors = validate_payload(result_payload)
    if errors:
        raise AssertionError("; ".join(errors))
    result_payload["output_stamp"] = utc_stamp()
    return {"payload": result_payload, "output_prefix": output_prefix}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", choices=["baseline", "derived", "wording_holdout", "faithfulness_audit", "all"],
        default="baseline",
    )
    parser.add_argument("--suite", choices=["auto", "daily", "release", "full"], default="auto")
    parser.add_argument("--output", default="")
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()
    env = bootstrap_eval_app()
    try:
        names = (
            ["baseline", "derived", "wording_holdout", "faithfulness_audit"]
            if args.dataset == "all" else [args.dataset]
        )
        for name in names:
            outcome = run_generation_only_eval(
                env, dataset_name=name, suite=args.suite,
                use_cache=not args.no_cache,
            )
            result = outcome["payload"]
            suite = result["dataset"].get("suite", "full")
            suffix = f"_{suite}" if suite != "full" else ""
            filename = args.output if (args.output and len(names) == 1) else (
                f"product_generation_only_{name}{suffix}.json"
            )
            write_result(filename, result)
            print(json.dumps({
                "dataset": name, "suite": suite,
                "questions": result["dataset"]["questions_evaluated"],
                "generation": {
                    key: result["generation"].get(key)
                    for key in ("status", "answer_accuracy", "abstention_accuracy")
                },
                "citations": {
                    key: result["citations"].get(key)
                    for key in ("citation_validity", "citation_precision", "citation_recall", "unsupported_claim_rate")
                },
                "output": filename,
            }, ensure_ascii=False))
    finally:
        env.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
