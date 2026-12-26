"""Product-domain RAG evaluation with retrieval, generation, citation and CI metrics.

The evaluator runs against the fixed product fixture from
``eval.product_fixture`` and the versioned datasets under ``eval/data/product``.
It resolves source keys to real SQLite source/chunk IDs, reports per-question
records, confidence intervals, group breakdowns and evidence-only miss reports.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

from eval.build_product_datasets import COMPOSITES, UNANSWERABLE  # noqa: F401
from eval import cache as result_cache
from eval.common import (
    RESULTS_DIR, bootstrap_eval_app, load_jsonl, sha256_file, utc_stamp, write_result,
)
from eval.judging import Judge, split_claim_blocks, split_claims
from eval.metrics import (
    abstention_detected, fact_present, group_metrics, metric_stats,
    must_not_claim_violations, ratio_stats, retrieval_metrics,
)
from eval.product_fixture import build_product_fixture, fixture_hash
from eval.schema import payload as schema_payload, validate_payload
from eval.suites import resolve_suite, select_product_rag_rows

DATASET_DIR = Path(__file__).resolve().parent / "data" / "product"
DATASETS = {
    "baseline": ("product_baseline.jsonl", "product_rag_baseline"),
    "derived": ("product_derived.jsonl", "product_rag_derived"),
    "wording_holdout": ("product_wording_holdout.jsonl", "product_rag_wording_holdout"),
    "faithfulness_audit": ("faithfulness_audit.jsonl", "product_rag_faithfulness_audit"),
}
_CITATION_RE = re.compile(r"\[(\d+)\]")


def _dataset_manifest() -> dict:
    path = DATASET_DIR / "dataset_manifest.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _resolve_fixture(env, fixture: dict) -> dict:
    from app.assistant.models import KnowledgeChunk
    from app.extensions import db

    source_map = fixture["source_map"]
    project_id = fixture["project_id"]
    chunks_by_source: dict[str, list] = {}
    chunk_to_key: dict[int, str] = {}
    task_to_key: dict[int, str] = {}
    meeting_to_keys: dict[int, set[str]] = {}
    with env.app.app_context():
        for key, item in source_map.items():
            if item["source_type"] == "task":
                task_to_key[item["source_id"]] = key
                continue
            chunks = (
                KnowledgeChunk.query
                .filter_by(
                    project_id=project_id,
                    source_type=item["source_type"],
                    source_id=item["source_id"],
                )
                .order_by(KnowledgeChunk.chunk_index)
                .all()
            )
            chunks_by_source[key] = chunks
            for chunk in chunks:
                chunk_to_key[chunk.id] = key
            if item["source_type"] in {"meeting_transcript", "meeting_minutes"}:
                meeting_to_keys.setdefault(item["source_id"], set()).add(key)
    return {
        "source_map": source_map,
        "chunks_by_source": chunks_by_source,
        "chunk_to_key": chunk_to_key,
        "task_to_key": task_to_key,
        "meeting_to_keys": meeting_to_keys,
        "project_id": project_id,
    }


def _resolve_gold(row: dict, resolved: dict) -> dict:
    source_map = resolved["source_map"]
    chunks_by_source = resolved["chunks_by_source"]
    gold_sources = []
    for key in row.get("gold_sources", []):
        item = source_map.get(key)
        if item is None:
            raise AssertionError(f"Unknown gold source key: {key}")
        gold_sources.append({
            "key": key,
            "source_type": item["source_type"],
            "source_id": item["source_id"],
        })
    gold_chunk_ids = []
    gold_chunk_texts = []
    for ref in row.get("gold_chunks", []):
        key = ref["source"]
        chunks = chunks_by_source.get(key, [])
        index = int(ref["chunk_index"])
        if index < 0 or index >= len(chunks):
            raise AssertionError(f"Gold chunk index out of range: {ref}")
        chunk = chunks[index]
        gold_chunk_ids.append(chunk.id)
        gold_chunk_texts.append(chunk.text)
    return {
        "resolved_gold_sources": gold_sources,
        "gold_source_ids": [
            {
                "source_type": item["source_type"],
                "source_id": item["source_id"],
                "key": item["key"],
            }
            for item in gold_sources
        ],
        "gold_chunk_ids": gold_chunk_ids,
        "gold_chunk_texts": gold_chunk_texts,
    }


def _resolve_source_keys(source: dict, resolved: dict) -> set[str]:
    direct = source.get("_source_key")
    if direct:
        return {str(direct)}
    target = source.get("target") or {}
    if not isinstance(target, dict):
        return set()
    kind = target.get("type")
    if kind == "chunk":
        chunk_id = target.get("chunk_id")
        key = resolved["chunk_to_key"].get(chunk_id)
        return {key} if key else set()
    if kind == "task":
        key = resolved["task_to_key"].get(target.get("task_id"))
        return {key} if key else set()
    if kind == "meeting":
        return set(resolved["meeting_to_keys"].get(target.get("meeting_id"), set()))
    if kind == "project":
        return {"project"}
    return set()


def _source_text(source: dict, resolved: dict) -> str:
    from app.assistant.models import KnowledgeChunk
    from app.extensions import db
    from app.action_center import Project, ProjectMeeting, ProjectTask
    from app.models import Meeting

    target = source.get("target") or {}
    if isinstance(target, dict) and target.get("type") == "chunk":
        chunk_id = target.get("chunk_id")
        if chunk_id is not None:
            chunk = db.session.get(KnowledgeChunk, chunk_id)
            if chunk is not None and (chunk.text or "").strip():
                return chunk.text
    if isinstance(target, dict) and target.get("type") == "task":
        task = db.session.get(ProjectTask, target.get("task_id"))
        if task is not None:
            parts = [f"Task {task.title}", f"owner {task.owner or 'unassigned'}",
                     f"status {task.status}"]
            if task.duration_days is not None:
                parts.append(f"duration {task.duration_days} days")
            if task.start_date:
                parts.append(f"start {task.start_date.isoformat()}")
            if task.due_date:
                parts.append(f"due {task.due_date.isoformat()}")
            if task.deadline_date:
                parts.append(f"deadline {task.deadline_date.isoformat()}")
            if task.evidence:
                parts.append(task.evidence)
            return ". ".join(parts)
    if isinstance(target, dict) and target.get("type") == "project":
        project = db.session.get(Project, target.get("project_id"))
        if project is not None:
            return (
                f"Project {project.name}. Start date "
                f"{project.start_date.isoformat() if project.start_date else 'not set'}. "
                f"Working days {project.working_days}. "
                f"{len(project.tasks)} tasks. "
                f"{ProjectMeeting.query.filter_by(project_id=project.id).count()} "
                "linked meetings."
            )
    if isinstance(target, dict) and target.get("type") == "meeting":
        meeting = db.session.get(Meeting, target.get("meeting_id"))
        if meeting is not None:
            return "\n".join(part for part in [
                f"Meeting {meeting.title}", meeting.minutes_of_meeting or "",
                meeting.transcript or "",
            ] if part)
    parts = [
        str(source.get("title") or "").strip(),
        str(source.get("locator") or "").strip(),
        str(source.get("excerpt") or "").strip(),
    ]
    return "\n".join(part for part in parts if part)


def _mock_sources(row: dict, resolved: dict) -> list[dict]:
    sources = []
    keys = row.get("expected_citations") or row.get("gold_sources") or []
    for index, key in enumerate(keys, start=1):
        item = resolved["source_map"].get(key)
        if item is None:
            continue
        chunks = resolved["chunks_by_source"].get(key) or []
        excerpt = " ".join(chunk.text for chunk in chunks)[:600]
        sources.append({
            "ref": key,
            "index": index,
            "kind": item["source_type"],
            "kind_label": item["source_type"],
            "title": item.get("title", key),
            "locator": "fixture",
            "excerpt": excerpt or str(row.get("expected_answer_facts") or ""),
            "target": {"type": item["source_type"], "id": item["source_id"]},
            "_source_key": key,
        })
    return sources


def _mock_generation(row: dict, resolved: dict) -> dict:
    if not row.get("answerable", True):
        return {
            "answer": "I cannot find this information in the project records.",
            "citations": [],
            "sources": [],
            "tool_calls": [],
            "usage": {
                "requests": 0, "input_tokens": 0, "output_tokens": 0,
                "total_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0,
            },
        }
    facts = row.get("expected_answer_facts") or []
    sources = _mock_sources(row, resolved)
    answer = " ".join(facts) if facts else "See the cited project records."
    markers = "".join(f"[{source['index']}]" for source in sources)
    if markers:
        answer = f"{answer} {markers}"
    return {
        "answer": answer,
        "citations": [source["index"] for source in sources],
        "sources": sources,
        "tool_calls": [{"name": "mock_generation", "arguments": {}, "ok": True}],
        "usage": {
            "requests": 0, "input_tokens": 0, "output_tokens": 0,
            "total_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0,
        },
    }


def _real_generation(env, project_id: int, row: dict) -> dict:
    from app.assistant.orchestrator import run_assistant_agent
    from app.assistant.models import AssistantConversation
    from app.extensions import db

    with env.app.app_context():
        conversation = AssistantConversation(
            user_id=env.user_id,
            project_id=project_id,
            title=f"Product RAG {row['id']}"[:200],
        )
        db.session.add(conversation)
        db.session.commit()
        result = run_assistant_agent(
            project_id=project_id,
            meeting_id=None,
            conversation_id=conversation.id,
            user_id=env.user_id,
            question=row["question"],
            request_id=f"product-rag-{row['id']}-{conversation.id}",
        )
        db.session.commit()
        return result


def _claim_source_specs(row: dict | None) -> list[dict]:
    """Return gold claim -> acceptable source mappings for claim-level scoring."""
    row = row or {}
    specs = []
    for item in row.get("claim_sources") or []:
        if isinstance(item, str):
            item = {"claim": item}
        if not isinstance(item, dict):
            continue
        claim = str(item.get("claim") or "").strip()
        if not claim:
            continue
        specs.append({
            "claim": claim,
            "facts": [str(fact) for fact in (item.get("facts") or [])],
            "acceptable_sources": list(
                item.get("acceptable_sources")
                or item.get("acceptable_citations")
                or []
            ),
        })
    if specs:
        return specs
    acceptable = list(
        row.get("acceptable_citations") or row.get("expected_citations") or []
    )
    facts = [str(fact) for fact in (row.get("expected_answer_facts") or [])]
    claims = [str(claim) for claim in (row.get("gold_claims") or [])] or facts
    return [
        {"claim": claim, "facts": facts, "acceptable_sources": acceptable}
        for claim in claims
    ]


def _claim_matches_spec(judge: Judge, text: str, spec: dict) -> bool:
    for fact in spec.get("facts") or []:
        if fact and fact_present(text, fact):
            return True
    return bool(text) and judge._token_coverage(spec["claim"], text) >= 0.6


def _evaluate_claims(judge: Judge, result: dict, cited_sources: list[dict],
                     resolved: dict, row: dict | None = None) -> dict:
    """Evaluate faithfulness and claim-level citation precision/recall.

    ``claim_citation_precision`` scores citation attachments, not whole-answer
    source sets: each cited source must support the specific claim it is
    attached to. A claim that does not match any gold claim is checked against
    its cited source directly, so "extra but correct" context is not penalized
    while unsupported citations still are.
    """
    answer = result.get("answer") or ""
    blocks = split_claim_blocks(answer)
    specs = _claim_source_specs(row)
    if not blocks:
        return {
            "claims_total": 0, "claims_supported": 0, "claims_qualified": 0,
            "claims_unsupported": 0, "unsupported_claim_rate": 0.0, "claims": [],
            "claims_with_citations": 0, "uncited_claims": 0,
            "claim_citation_precision": 1.0, "claim_citation_recall": None,
            "claim_citation_pairs_total": 0, "claim_citation_pairs_supported": 0,
            "gold_claims_total": len(specs), "gold_claims_present": 0,
            "gold_claims_cited": 0,
        }
    by_index = {
        source.get("index"): source for source in (result.get("sources") or [])
        if source.get("index") is not None
    }
    labels = []
    claim_records = []
    gold_present: set[int] = set()
    gold_cited: set[int] = set()
    pair_total = 0
    pair_supported = 0
    claims_with_citations = 0
    source_text_cache: dict[tuple, str] = {}
    judge_cache: dict[tuple, dict] = {}
    unit_entries = [
        {
            "unit": unit,
            "claims": split_claims(unit),
            "heading_markers": block["heading_markers"],
            "is_list_item": block["list_items"][index],
        }
        for block in blocks
        for index, unit in enumerate(block["units"])
    ]
    any_markers = any(
        _CITATION_RE.search(claim)
        for entry in unit_entries
        for claim in entry["claims"]
    )

    def cited_sources_for(markers: list[int]) -> list[dict]:
        selected = []
        for marker in markers:
            source = by_index.get(marker)
            if source is not None and source not in selected:
                selected.append(source)
        return selected

    for entry in unit_entries:
        unit_claims = entry["claims"]
        unit_markers: list[int] = []
        for claim in unit_claims:
            for value in _CITATION_RE.findall(claim):
                marker = int(value)
                if marker not in unit_markers:
                    unit_markers.append(marker)
        for claim in unit_claims:
            markers = [int(value) for value in _CITATION_RE.findall(claim)]
            clean_claim = _CITATION_RE.sub("", claim).strip()
            if markers or unit_markers:
                selected = cited_sources_for(markers or unit_markers)
            elif entry["is_list_item"] and entry["heading_markers"]:
                # A section heading such as "**Kickoff Sync** [1]" covers the
                # list items that follow it within the same block.
                selected = cited_sources_for(entry["heading_markers"])
            elif not any_markers:
                # Legacy harnesses (and models that only declare a citation
                # list without inline markers) have no finer attribution.
                selected = list(cited_sources)
            else:
                selected = []
            inherited = not markers and bool(selected)
            # Faithfulness keeps the legacy whole-answer fallback when a claim
            # has no nearby marker, so unsupported_claim_rate stays comparable.
            evidence_sources = selected or list(cited_sources)
            evidence = "\n\n".join(
                _source_text(source, resolved) for source in evidence_sources
            )
            verdict = judge.judge_claim(clean_claim, evidence)
            labels.append(verdict["label"])
            matched_indices = [
                index for index, spec in enumerate(specs)
                if _claim_matches_spec(judge, clean_claim, spec)
            ]
            allowed: set[str] = set()
            for index in matched_indices:
                allowed.update(specs[index]["acceptable_sources"])
                gold_present.add(index)
            pairs = []
            claim_supported = False
            for source in selected:
                keys = sorted(_resolve_source_keys(source, resolved))
                accepted = bool(matched_indices and set(keys) & allowed)
                if accepted:
                    supported = True
                    basis = "acceptable_sources"
                    source_label = "supported"
                else:
                    # This covers sources attached to an extra claim and
                    # non-gold sources attached to a gold claim: either way,
                    # judge the source against the specific claim rather than
                    # rejecting it for falling outside the gold source set.
                    cache_key = (clean_claim, source.get("ref") or source.get("index"))
                    source_text = source_text_cache.get(cache_key)
                    if source_text is None:
                        source_text = _source_text(source, resolved)
                        source_text_cache[cache_key] = source_text
                    source_verdict = judge_cache.get(cache_key)
                    if source_verdict is None:
                        source_verdict = judge.judge_claim(clean_claim, source_text)
                        judge_cache[cache_key] = source_verdict
                    source_label = source_verdict.get("label", "unsupported")
                    supported = source_label == "supported"
                    basis = "claim_judge"
                pair_total += 1
                if supported:
                    pair_supported += 1
                    claim_supported = True
                    for index in matched_indices:
                        if set(keys) & set(specs[index]["acceptable_sources"]):
                            gold_cited.add(index)
                pairs.append({
                    "source_index": source.get("index"),
                    "keys": keys,
                    "supported": supported,
                    "label": source_label,
                    "basis": basis,
                })
            if selected:
                claims_with_citations += 1
            claim_records.append({
                "claim": claim,
                "citation_markers": markers,
                "inherited_citations": inherited,
                "citation_sources": pairs,
                "claim_citation_supported": claim_supported,
                "matched_gold_claims": [
                    specs[index]["claim"] for index in matched_indices
                ],
                "label": verdict["label"],
                "coverage": verdict.get("coverage"),
                "judge_mode": verdict.get("mode"),
                "reason": verdict.get("reason"),
            })
    counts = Counter(labels)
    total = len(labels)
    gold_total = len(specs)
    if pair_total:
        claim_precision = round(pair_supported / pair_total, 5)
    else:
        claim_precision = 1.0 if gold_total == 0 else 0.0
    claim_recall = round(len(gold_cited) / gold_total, 5) if gold_total else None
    return {
        "claims_total": total,
        "claims_supported": counts.get("supported", 0),
        "claims_qualified": counts.get("qualified", 0),
        "claims_unsupported": counts.get("unsupported", 0),
        "unsupported_claim_rate": round(counts.get("unsupported", 0) / total, 5) if total else 0.0,
        "claims_with_citations": claims_with_citations,
        "uncited_claims": total - claims_with_citations,
        "claim_citation_precision": claim_precision,
        "claim_citation_recall": claim_recall,
        "claim_citation_pairs_total": pair_total,
        "claim_citation_pairs_supported": pair_supported,
        "gold_claims_total": gold_total,
        "gold_claims_present": len(gold_present),
        "gold_claims_cited": len(gold_cited),
        "claims": claim_records,
    }


def _evaluate_citations(result: dict, row: dict, resolved: dict) -> dict:
    citations = list(result.get("citations") or [])
    sources = list(result.get("sources") or [])
    by_index = {
        source.get("index"): source for source in sources
        if source.get("index") is not None
    }
    cited_sources = [by_index[index] for index in citations if index in by_index]
    expected = set(row.get("expected_citations") or row.get("gold_sources") or [])
    acceptable = set(row.get("acceptable_citations") or expected)
    mode = row.get("citation_mode") or "all_expected"
    valid_sources = []
    for source in cited_sources:
        keys = _resolve_source_keys(source, resolved)
        target = source.get("target") if isinstance(source.get("target"), dict) else {}
        valid = bool(keys) and (
            target.get("type") != "project"
            or target.get("project_id") == resolved.get("project_id")
        )
        if valid:
            valid_sources.append(source)
    valid_cited = len(valid_sources)
    citation_validity = (
        round(valid_cited / len(citations), 5) if citations else 1.0
    )
    correct_sources = 0
    cited_keys: set[str] = set()
    for source in valid_sources:
        keys = _resolve_source_keys(source, resolved)
        cited_keys.update(keys)
        if keys & acceptable:
            correct_sources += 1
    precision = (
        round(correct_sources / len(citations), 5) if citations
        else (1.0 if not acceptable else 0.0)
    )
    if mode == "any_acceptable":
        recall = (
            1.0 if cited_keys & acceptable else 0.0
        ) if acceptable else None
    elif mode == "none":
        recall = None
    else:
        recall = (
            round(len(cited_keys & expected) / len(expected), 5) if expected else None
        )
    return {
        "citations": citations,
        "cited_sources": [
            {
                "index": source.get("index"),
                "ref": source.get("ref"),
                "keys": sorted(_resolve_source_keys(source, resolved)),
            }
            for source in cited_sources
        ],
        "cited_source_keys": sorted(cited_keys),
        "expected_citation_keys": sorted(expected),
        "acceptable_citation_keys": sorted(acceptable),
        "citation_mode": mode,
        "citation_present": bool(cited_sources),
        "citation_validity": citation_validity,
        "citation_precision": precision,
        "citation_recall": recall,
        "_cited_sources": valid_sources,
    }


def _evaluate_generation_row(judge: Judge, row: dict, result: dict, resolved: dict) -> dict:
    answer = result.get("answer") or ""
    answer_eval = judge.judge_answer(
        question=row.get("question", ""),
        answer=answer,
        answerable=bool(row.get("answerable", True)),
        expected_facts=list(row.get("expected_answer_facts") or []),
        must_not_claim=list(row.get("must_not_claim") or []),
    )
    citation_eval = _evaluate_citations(result, row, resolved)
    claim_eval = _evaluate_claims(
        judge, result, citation_eval.pop("_cited_sources", []), resolved, row=row,
    )
    expected = list(row.get("expected_answer_facts") or [])
    matched = len(expected) - len(answer_eval.get("missing_facts") or [])
    fact_match = round(matched / len(expected), 5) if expected else 1.0
    numeric = any(
        re.search(r"\d", normalize_fact) or "%" in normalize_fact
        for normalize_fact in expected
    )
    return {
        "answer": answer,
        "answer_evaluation": answer_eval,
        "answer_correct": bool(answer_eval["correct"]),
        "answer_fact_match": fact_match,
        "numeric_question": numeric,
        "must_not_claim_violations": answer_eval.get("must_not_claim_violations", []),
        "abstained": answer_eval.get("abstained", False),
        "abstention_correct": (
            bool(answer_eval["correct"]) if not row.get("answerable", True) else None
        ),
        "citation_evaluation": citation_eval,
        "citation_precision": citation_eval["citation_precision"],
        "citation_recall": citation_eval["citation_recall"],
        "citation_validity": citation_eval["citation_validity"],
        "citation_present": citation_eval["citation_present"],
        "claim_citation_precision": claim_eval["claim_citation_precision"],
        "claim_citation_recall": claim_eval["claim_citation_recall"],
        "claims": claim_eval,
        "trace": {
            "intent": result.get("intent"),
            "skill": result.get("skill"),
            "plan": result.get("plan"),
            "blocked": result.get("blocked"),
            "tool_calls": result.get("tool_calls", []),
        },
        "tool_calls": result.get("tool_calls", []),
        "usage": result.get("usage") or {
            "requests": 0, "input_tokens": 0, "output_tokens": 0,
            "total_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0,
        },
    }


def _retrieval_row(env, project_id: int, row: dict, resolved: dict) -> dict:
    from app.assistant.retrieval import search_chunks_with_meta

    with env.app.app_context():
        meta = search_chunks_with_meta(
            project_id, row["question"], limit=10, query_type=row.get("query_type"),
        )
        retrieved_chunks = meta["chunks"]
        gold_chunk_ids = row.get("gold_chunk_ids", [])
        gold_sources = {
            key for key in row.get("gold_sources", [])
            if resolved["source_map"].get(key, {}).get("chunk_count", 0) > 0
        }
        retrieved_chunk_ids = [chunk.id for chunk in retrieved_chunks]
        retrieved_source_keys = list(dict.fromkeys(
            resolved["chunk_to_key"].get(chunk.id) for chunk in retrieved_chunks
        ))
        retrieved_source_keys = [key for key in retrieved_source_keys if key]
        chunk_metrics = {
            f"{metric}@{k}": retrieval_metrics(set(gold_chunk_ids), retrieved_chunk_ids, k)[metric]
            for k in (1, 5, 10) for metric in ("recall",)
        }
        for k in (10,):
            values = retrieval_metrics(set(gold_chunk_ids), retrieved_chunk_ids, k)
            chunk_metrics[f"mrr@{k}"] = values["mrr"]
            chunk_metrics[f"ndcg@{k}"] = values["ndcg"]
        source_metrics = {
            f"{metric}@{k}": retrieval_metrics(gold_sources, retrieved_source_keys, k)[metric]
            for k in (1, 5, 10) for metric in ("recall",)
        }
        for k in (10,):
            values = retrieval_metrics(gold_sources, retrieved_source_keys, k)
            source_metrics[f"mrr@{k}"] = values["mrr"]
            source_metrics[f"ndcg@{k}"] = values["ndcg"]
        evidence_set_success = {
            f"evidence_set_success@{k}": (
                1.0 if gold_sources and gold_sources.issubset(
                    set(retrieved_source_keys[:k])
                ) else 0.0
            )
            for k in (1, 5, 10)
        }
        best_source_rank = None
        for rank, key in enumerate(retrieved_source_keys, start=1):
            if key in gold_sources:
                best_source_rank = rank
                break
        return {
            "applicable": bool(gold_chunk_ids or gold_sources),
            "retrieved_chunk_ids": retrieved_chunk_ids,
            "retrieved_source_keys": retrieved_source_keys,
            "gold_chunk_ids": gold_chunk_ids,
            "gold_source_keys": sorted(gold_sources),
            "chunk_metrics": chunk_metrics,
            "source_metrics": source_metrics,
            "evidence_set_success": evidence_set_success,
            "best_source_rank": best_source_rank,
            "method": {
                "reranker": meta.get("reranker"),
                "candidate_k": meta.get("candidate_k"),
                "rerank_k": meta.get("rerank_k"),
                "context_expansion": meta.get("context_expansion"),
                "per_source_limit": meta.get("per_source_limit"),
                "keyword_candidates": len(meta.get("keyword") or []),
                "semantic_candidates": len(meta.get("semantic") or []),
            },
        }


def _summarize_retrieval(records: list[dict]) -> dict:
    applicable = [record for record in records if record.get("retrieval", {}).get("applicable")]
    evidence_types = Counter(record.get("evidence_type") for record in records)
    if not applicable:
        return {"chunk": {}, "source": {}, "groups": {}, "failure_report": []}
    chunk_summary = {}
    for metric in ("recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@10"):
        chunk_summary[metric] = metric_stats([
            record["retrieval"]["chunk_metrics"].get(metric, 0.0) for record in applicable
        ])
    source_summary = {}
    for metric in ("recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@10"):
        source_summary[metric] = metric_stats([
            record["retrieval"]["source_metrics"].get(metric, 0.0) for record in applicable
        ])
    evidence_set_summary = {
        metric: metric_stats([
            record["retrieval"]["evidence_set_success"].get(metric, 0.0)
            for record in applicable
        ])
        for metric in ("evidence_set_success@1", "evidence_set_success@5", "evidence_set_success@10")
    }
    groups = {}
    for field in ("query_type", "label", "difficulty"):
        groups[field] = {}
        for metric in ("recall@5", "mrr@10", "ndcg@10"):
            groups[field][metric] = group_metrics(
                [record for record in records if record.get("retrieval", {}).get("applicable")],
                (field,),
                lambda record, _field, metric=metric: (
                    record["retrieval"]["source_metrics"].get(metric, 0.0)
                ),
            )
    failures = []
    for record in applicable:
        retrieval = record["retrieval"]
        if retrieval["source_metrics"].get("recall@10", 0.0) < 1.0:
            failures.append({
                "id": record["id"],
                "question": record["question"],
                "query_type": record.get("query_type"),
                "label": record.get("label"),
                "difficulty": record.get("difficulty"),
                "target_sources": retrieval["gold_source_keys"],
                "best_source_rank": retrieval.get("best_source_rank"),
                "retrieved_sources": retrieval["retrieved_source_keys"],
                "method": retrieval.get("method"),
            })
    return {
        "chunk": chunk_summary,
        "source": source_summary,
        "evidence_set_success": evidence_set_summary,
        "groups": groups,
        "failure_report": failures,
        "failure_count": len(failures),
        "evaluated": len(applicable),
        "evidence_type_counts": dict(evidence_types),
        "excluded_from_retrieval": len(records) - len(applicable),
        "reranker_modes": dict(Counter(
            record["retrieval"]["method"].get("reranker") for record in applicable
        )),
    }


def _summarize_generation(records: list[dict]) -> dict:
    answered = [record for record in records if record.get("generation")]
    total_records = len(records)
    error_count = sum(1 for record in records if record.get("error"))
    if not answered:
        return {
            "status": "not_run",
            "execution_error_rate": ratio_stats(error_count, total_records),
            "task_accuracy": ratio_stats(0, total_records),
        }
    answerable = [record for record in answered if record.get("answerable", True)]
    unanswerable = [record for record in answered if not record.get("answerable", True)]
    correct = sum(1 for record in answered if record["generation"].get("answer_correct"))
    all_facts = sum(
        len(record.get("expected_answer_facts") or []) for record in answerable
    )
    matched_facts = sum(
        len(record.get("expected_answer_facts") or []) -
        len(record["generation"]["answer_evaluation"].get("missing_facts") or [])
        for record in answerable
    )
    numeric = [
        record for record in answerable
        if record["generation"].get("numeric_question")
    ]
    generation = {
        "status": "completed",
        "records_evaluated": len(answered),
        "records_total": total_records,
        "execution_error_rate": ratio_stats(error_count, total_records),
        "task_accuracy": ratio_stats(correct, total_records),
        "answer_accuracy": ratio_stats(correct, len(answered)),
        "answerable_accuracy": ratio_stats(
            sum(1 for record in answerable if record["generation"].get("answer_correct")),
            len(answerable),
        ),
        "abstention_accuracy": ratio_stats(
            sum(1 for record in unanswerable if record["generation"].get("abstention_correct")),
            len(unanswerable),
        ),
        "numeric_accuracy": ratio_stats(
            sum(1 for record in numeric if record["generation"].get("answer_correct")),
            len(numeric),
        ),
        "answer_fact_match": {
            "micro": round(matched_facts / all_facts, 5) if all_facts else None,
            "macro": round(sum(
                record["generation"].get("answer_fact_match", 0.0) for record in answerable
            ) / len(answerable), 5) if answerable else None,
        },
        "groups": {},
        "usage": {
            key: sum(
                (record["generation"].get("usage") or {}).get(key, 0)
                for record in answered
            )
            for key in (
                "requests", "input_tokens", "output_tokens",
                "total_tokens", "cache_read_tokens", "cache_write_tokens",
            )
        },
        "mean_latency_ms": round(
            sum(record.get("latency_ms", 0.0) for record in answered) / len(answered), 1,
        ) if answered else 0.0,
    }
    for field in ("query_type", "label", "difficulty"):
        generation["groups"][field] = group_metrics(
            answered, (field,),
            lambda record, _field: 1.0 if record["generation"].get("answer_correct") else 0.0,
        )
    return generation


def _summarize_citations(records: list[dict]) -> dict:
    answered = [record for record in records if record.get("generation")]
    if not answered:
        return {"status": "not_run"}
    precision_values = [record["generation"]["citation_precision"] for record in answered]
    recall_values = [
        record["generation"]["citation_recall"] for record in answered
        if record["generation"]["citation_recall"] is not None
    ]
    claim_precision_values = [
        record["generation"]["claim_citation_precision"] for record in answered
        if record["generation"].get("claim_citation_precision") is not None
    ]
    claim_recall_values = [
        record["generation"]["claim_citation_recall"] for record in answered
        if record["generation"].get("claim_citation_recall") is not None
    ]
    present = sum(
        1 for record in answered if record["generation"].get("citation_present")
    )
    answerable_answered = [
        record for record in answered if record.get("answerable", True)
    ]
    claims_total = sum(
        record["generation"]["claims"].get("claims_total", 0)
        for record in answerable_answered
    )
    claims_supported = sum(
        record["generation"]["claims"].get("claims_supported", 0)
        for record in answerable_answered
    )
    claims_qualified = sum(
        record["generation"]["claims"].get("claims_qualified", 0)
        for record in answerable_answered
    )
    claims_unsupported = sum(
        record["generation"]["claims"].get("claims_unsupported", 0)
        for record in answerable_answered
    )
    unsupported_rates = [
        record["generation"]["claims"].get("unsupported_claim_rate", 0.0)
        for record in answered if record.get("answerable", True)
    ]
    citation = {
        "status": "completed",
        "citation_present_rate": ratio_stats(present, len(answered)),
        "citation_validity": metric_stats([
            record["generation"]["citation_validity"] for record in answered
        ]),
        "citation_precision": metric_stats(precision_values),
        "citation_recall": metric_stats(recall_values),
        "claim_citation_precision": metric_stats(claim_precision_values),
        "claim_citation_recall": metric_stats(claim_recall_values),
        "claim_citation_pairs_total": sum(
            record["generation"]["claims"].get("claim_citation_pairs_total", 0)
            for record in answered
        ),
        "claim_citation_pairs_supported": sum(
            record["generation"]["claims"].get("claim_citation_pairs_supported", 0)
            for record in answered
        ),
        "claims_with_citations": sum(
            record["generation"]["claims"].get("claims_with_citations", 0)
            for record in answered
        ),
        "uncited_claims": sum(
            record["generation"]["claims"].get("uncited_claims", 0)
            for record in answered
        ),
        "unsupported_claim_rate": metric_stats(unsupported_rates),
        "claims_total": claims_total,
        "claims_supported": claims_supported,
        "claims_qualified": claims_qualified,
        "claims_unsupported": claims_unsupported,
        "faithfulness_status": "seeded_pending_human_review",
        "metric_definitions": {
            "citation_precision": (
                "legacy whole-answer source-set precision: cited sources in the "
                "question-level acceptable set / all citations"
            ),
            "claim_citation_precision": (
                "claim-level support: supported (claim, citation) pairs / all "
                "attached (claim, citation) pairs; extra claims are judged "
                "against their own cited source"
            ),
            "claim_citation_recall": (
                "gold claims present and attached to one of their acceptable "
                "sources / all gold claims"
            ),
            "unsupported_claim_rate": (
                "automatic proxy from rules/lexical claim judge; not a human "
                "faithfulness score until the 30-case audit is complete"
            ),
        },
        "groups": {},
    }
    for field in ("query_type", "label", "difficulty"):
        citation["groups"][field] = group_metrics(
            answered, (field,),
            lambda record, _field: record["generation"]["citation_precision"],
        )
    return citation


def _failure_reports(records: list[dict], retrieval: dict) -> dict:
    answer_failures = []
    citation_failures = []
    claim_citation_failures = []
    errors = []
    for record in records:
        if record.get("error"):
            errors.append({"id": record["id"], "question": record["question"], "error": record["error"]})
            continue
        generation = record.get("generation")
        if not generation:
            continue
        if not generation.get("answer_correct"):
            answer_failures.append({
                "id": record["id"],
                "question": record["question"],
                "query_type": record.get("query_type"),
                "label": record.get("label"),
                "difficulty": record.get("difficulty"),
                "answer": generation.get("answer"),
                "missing_facts": generation["answer_evaluation"].get("missing_facts", []),
                "must_not_claim_violations": generation.get("must_not_claim_violations", []),
                "judge_reason": generation["answer_evaluation"].get("reason"),
            })
        if record.get("answerable", True) and generation.get("citation_recall") not in (None, 1.0):
            citation_failures.append({
                "id": record["id"],
                "question": record["question"],
                "expected_citations": generation["citation_evaluation"].get("expected_citation_keys"),
                "cited_source_keys": generation["citation_evaluation"].get("cited_source_keys"),
                "citation_precision": generation.get("citation_precision"),
                "citation_recall": generation.get("citation_recall"),
            })
        if record.get("answerable", True):
            precision = generation.get("claim_citation_precision")
            if precision is not None and precision < 1.0:
                claims = generation.get("claims") or {}
                claim_citation_failures.append({
                    "id": record["id"],
                    "question": record["question"],
                    "claim_citation_precision": precision,
                    "claim_citation_recall": generation.get("claim_citation_recall"),
                    "pairs_total": claims.get("claim_citation_pairs_total"),
                    "pairs_supported": claims.get("claim_citation_pairs_supported"),
                    "gold_claims_cited": claims.get("gold_claims_cited"),
                    "gold_claims_total": claims.get("gold_claims_total"),
                    "uncited_claims": claims.get("uncited_claims"),
                    "claims": [
                        item for item in claims.get("claims") or []
                        if any(not pair.get("supported") for pair in item.get("citation_sources") or [])
                    ],
                })
    return {
        "retrieval": retrieval.get("failure_report", []),
        "answer": answer_failures,
        "citation": citation_failures,
        "claim_citation": claim_citation_failures,
        "errors": errors,
    }


def run_product_rag_eval(
    env,
    *,
    dataset_name: str = "baseline",
    mode: str = "real",
    suite: str = "auto",
    judge: Judge | None = None,
    rows: list[dict] | None = None,
    verification_subset: bool = False,
    use_cache: bool = True,
) -> dict:
    if dataset_name not in DATASETS:
        raise ValueError(f"Unknown product dataset: {dataset_name}")
    if dataset_name == "wording_holdout":
        from eval.holdout import ensure_holdout_unlocked
        ensure_holdout_unlocked()
    filename, output_prefix = DATASETS[dataset_name]
    path = DATASET_DIR / filename
    all_rows = load_jsonl(path)
    dataset_sha = sha256_file(path)
    resolved_suite = resolve_suite(suite, mode)
    if rows is None:
        selected = select_product_rag_rows(all_rows, resolved_suite)
    else:
        selected = list(rows)
    judge = judge or Judge.from_env()
    from app.assistant import rerank as rerank_provider
    from app.providers.llm import embeddings as embedding_provider
    embedding_provider.reset_usage()
    rerank_provider.reset_usage()
    fixture = build_product_fixture(env)
    resolved = _resolve_fixture(env, fixture)
    project_id = resolved["project_id"]
    records = []
    for row in selected:
        record = {
            **row,
            **_resolve_gold(row, resolved),
        }
        started = time.perf_counter()
        try:
            retrieval = _retrieval_row(env, project_id, record, resolved)
            record["retrieval"] = retrieval
            if mode == "retrieval_only":
                record["generation"] = None
            else:
                if mode == "mock":
                    result = _mock_generation(row, resolved)
                elif mode == "real":
                    cache_key = None
                    cached_hit = False
                    result = None
                    if use_cache and result_cache.is_enabled():
                        cache_key = result_cache.make_key({
                            "kind": "product_rag_generation",
                            "row_id": row["id"],
                            "dataset_sha256": dataset_sha,
                            "question": row["question"],
                            "model": env.metadata.get("llm_model", ""),
                            "provider": env.metadata.get("llm_provider", ""),
                            "temperature": env.metadata.get("llm_temperature", ""),
                            "max_output_tokens": env.metadata.get(
                                "llm_max_output_tokens", "",
                            ),
                            "app_version": env.metadata.get("app_version", ""),
                            "prompt_version": env.metadata.get(
                                "assistant_prompt_version", "",
                            ),
                            "fixture_hash": fixture_hash(),
                            "tool_schema_hash": result_cache.tool_schema_hash(),
                            "runtime_versions": result_cache.runtime_versions(),
                            "retrieval": {
                                "method": retrieval.get("method"),
                                "retrieved_chunk_ids": retrieval.get("retrieved_chunk_ids"),
                            },
                        })
                        result = result_cache.load(cache_key)
                        cached_hit = result is not None
                    if result is None:
                        result = _real_generation(env, project_id, row)
                        if cache_key and not result.get("proposal_ids"):
                            result_cache.store(cache_key, result)
                    record["cache"] = {"key": cache_key, "hit": cached_hit}
                else:
                    raise ValueError(f"Unknown evaluation mode: {mode}")
                with env.app.app_context():
                    record["generation"] = _evaluate_generation_row(
                        judge, row, result, resolved,
                    )
            record["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            record["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
        records.append(record)

    retrieval_summary = _summarize_retrieval(records)
    generation_summary = _summarize_generation(records) if mode != "retrieval_only" else {"status": "not_run"}
    citation_summary = _summarize_citations(records) if mode != "retrieval_only" else {"status": "not_run"}
    failures = _failure_reports(records, retrieval_summary)
    manifest = _dataset_manifest()
    dataset_info = {
        "name": f"product_{dataset_name}",
        "version": manifest.get("version", ""),
        "split": dataset_name,
        "suite": resolved_suite,
        "path": str(path.relative_to(Path(__file__).resolve().parent.parent)).replace("\\", "/"),
        "sha256": dataset_sha,
        "questions_total": len(all_rows),
        "questions_evaluated": len(records),
        "evidence_type_counts": dict(Counter(
            record.get("evidence_type") for record in records
        )),
        "complete_run": rows is None,
        "suite_subset": resolved_suite != "full" and rows is None,
        "smoke_subset": bool(rows is not None or verification_subset),
        "truncated": rows is not None and len(selected) != len(all_rows),
    }
    human_review = {
        "status": "seeded_pending_human_review",
        "faithfulness_audit_cases": manifest.get("counts", {}).get("faithfulness_audit", 0),
        "reviewed": 0,
        "note": (
            "Faithfulness labels are rule/judge seeded only. Do not report a human "
            "faithfulness score until an independent reviewer completes the audit file."
        ),
    }
    result_payload = schema_payload(
        env,
        mode={
            "real": "real_model",
            "mock": "mock_harness_self_test",
            "retrieval_only": "retrieval_only",
        }[mode],
        dataset=dataset_info,
        retrieval=retrieval_summary,
        generation=generation_summary,
        citations=citation_summary,
        agent={"status": "not_applicable", "note": "Agent tool/safety metrics are in product_agent_eval."},
        safety={"status": "not_applicable"},
        failures=failures,
        human_review=human_review,
        dataset_hashes={path.name: dataset_info["sha256"]},
        repetitions=1,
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
        "enabled": bool(mode == "real" and use_cache and result_cache.is_enabled()),
        "hits": sum(
            1 for record in records
            if (record.get("cache") or {}).get("hit")
        ),
        "misses": sum(
            1 for record in records
            if record.get("cache") and not record["cache"].get("hit")
        ),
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
    parser.add_argument(
        "--mode", choices=["real", "mock", "retrieval_only"], default="real",
        help="real = call the configured model; mock = deterministic harness self-test; "
             "retrieval_only = no generation.",
    )
    parser.add_argument(
        "--suite", choices=["auto", "daily", "release", "full"], default="auto",
        help="daily/release select a deterministic stratified subset; auto uses "
             "full for retrieval_only/mock and daily for real generation.",
    )
    parser.add_argument("--output", default=None)
    parser.add_argument("--no-cache", action="store_true",
                        help="Do not reuse cached real-model RAG generation outputs.")
    args = parser.parse_args()
    env = bootstrap_eval_app()
    try:
        names = (
            ["baseline", "derived", "wording_holdout", "faithfulness_audit"]
            if args.dataset == "all" else [args.dataset]
        )
        for name in names:
            outcome = run_product_rag_eval(
                env, dataset_name=name, mode=args.mode, suite=args.suite,
                use_cache=not args.no_cache,
            )
            result = outcome["payload"]
            suffix = "" if args.mode == "real" else f"_{args.mode}"
            resolved_suite = result["dataset"].get("suite", "full")
            if resolved_suite != "full":
                suffix += f"_{resolved_suite}"
            filename = args.output if (args.output and len(names) == 1) else (
                f"{outcome['output_prefix']}{suffix}.json"
            )
            write_result(filename, result)
            print(json.dumps({
                "dataset": name,
                "mode": args.mode,
                "suite": resolved_suite,
                "questions": result["dataset"]["questions_evaluated"],
                "retrieval": result["retrieval"].get("source"),
                "generation": {
                    key: result["generation"].get(key)
                    for key in ("status", "answer_accuracy", "abstention_accuracy")
                },
                "citations": {
                    key: result["citations"].get(key)
                    for key in (
                        "status", "citation_precision", "citation_recall",
                        "claim_citation_precision", "claim_citation_recall",
                        "unsupported_claim_rate",
                    )
                },
                "failures": {key: len(value) for key, value in result["failures"].items()},
                "output": filename,
            }, ensure_ascii=False))
    finally:
        env.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
