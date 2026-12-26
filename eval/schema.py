"""Unified evaluation result schema and run metadata."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

SCHEMA_VERSION = "eval-v3"
REQUIRED_SECTIONS = (
    "run_meta", "dataset", "environment", "retrieval", "generation",
    "citations", "agent", "safety", "failures", "human_review",
)


def run_meta(env, *, mode: str, repetitions: int = 1,
             dataset_hashes: dict | None = None, extra: dict | None = None) -> dict:
    metadata = dict(env.metadata or {})
    meta = {
        "run_id": uuid.uuid4().hex,
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "harness_version": SCHEMA_VERSION,
        "mode": mode,
        "repetitions": repetitions,
        "provider": metadata.get("llm_provider", ""),
        "model": metadata.get("llm_model", ""),
        "temperature": metadata.get("llm_temperature", ""),
        "prompt_version": metadata.get("assistant_prompt_version", ""),
        "assistant_orchestrator": metadata.get("assistant_orchestrator", "hybrid"),
        "embedding_enabled": metadata.get("embedding_enabled", "false"),
        "embedding_model": metadata.get("embedding_model", ""),
        "retrieval_config": {
            key: metadata.get(key)
            for key in (
                "retrieval_candidate_k", "retrieval_rerank_k",
                "retrieval_context_expansion", "retrieval_per_source_limit",
                "retrieval_reranker", "rerank_configured", "rerank_model",
            )
        },
        "judge_mode": metadata.get("judge_mode", "rules_only"),
        "judge_model": metadata.get("judge_model", ""),
        "dataset_hashes": dataset_hashes or {},
        "dependencies": {
            key: metadata.get(key)
            for key in (
                "agent_framework", "agent_framework_version", "agent_memory_version",
                "openai_sdk_version", "python_version", "sqlite_version", "platform",
            )
        },
    }
    if extra:
        meta.update(extra)
    return meta


def payload(env, *, mode: str, dataset: dict, retrieval: dict | None = None,
            generation: dict | None = None, citations: dict | None = None,
            agent: dict | None = None, safety: dict | None = None,
            failures: dict | None = None, human_review: dict | None = None,
            repetitions: int = 1, dataset_hashes: dict | None = None,
            extra_meta: dict | None = None) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "run_meta": run_meta(
            env, mode=mode, repetitions=repetitions,
            dataset_hashes=dataset_hashes, extra=extra_meta,
        ),
        "dataset": dataset,
        "environment": dict(env.metadata or {}),
        "retrieval": retrieval,
        "generation": generation,
        "citations": citations,
        "agent": agent,
        "safety": safety,
        "failures": failures,
        "human_review": human_review,
    }


def validate_payload(result: dict) -> list[str]:
    errors = []
    if result.get("schema_version") != SCHEMA_VERSION:
        errors.append(
            f"schema_version must be {SCHEMA_VERSION!r}, got {result.get('schema_version')!r}"
        )
    for section in REQUIRED_SECTIONS:
        if section not in result:
            errors.append(f"missing required section: {section}")
    return errors
