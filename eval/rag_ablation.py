"""Run retrieval-only RAG ablations with fresh eval databases.

Each configuration gets its own isolated eval app because the fixture build
indexes chunks using the active embedding/rerank settings. The source database
is copied by ``bootstrap_eval_app`` and never mutated.
"""
from __future__ import annotations

import argparse
import json
import os

from eval.common import bootstrap_eval_app, utc_stamp, write_result
from eval.product_rag_eval import run_product_rag_eval

DEFAULT_BASE = {
    "embedding_base_url": "http://127.0.0.1:8020/v1",
    "embedding_api_key": "",
    "embedding_model": "BAAI/bge-m3",
    "rerank_base_url": "http://127.0.0.1:8020",
    "rerank_api_key": "",
    "rerank_model": "BAAI/bge-reranker-base",
    "retrieval_candidate_k": "50",
    "retrieval_rerank_k": "10",
    "retrieval_context_expansion": "true",
    "retrieval_per_source_limit": "3",
}

CONFIGS = {
    "fts_only": {
        "embedding_enabled": "false",
        "retrieval_sparse_enabled": "false",
        "retrieval_reranker": "none",
    },
    "dense": {
        "embedding_enabled": "true",
        "retrieval_sparse_enabled": "false",
        "retrieval_reranker": "none",
    },
    "rerank_only": {
        "embedding_enabled": "false",
        "retrieval_sparse_enabled": "false",
        "retrieval_reranker": "cross_encoder",
    },
    "dense_rerank": {
        "embedding_enabled": "true",
        "retrieval_sparse_enabled": "false",
        "retrieval_reranker": "cross_encoder",
    },
    "dense_sparse_rerank": {
        "embedding_enabled": "true",
        "retrieval_sparse_enabled": "true",
        "retrieval_reranker": "cross_encoder",
    },
}

_META_KEYS = (
    "llm_provider", "llm_model", "llm_temperature", "assistant_prompt_version",
    "assistant_orchestrator", "embedding_enabled", "embedding_model",
    "retrieval_candidate_k", "retrieval_rerank_k",
    "retrieval_context_expansion", "retrieval_per_source_limit",
    "retrieval_reranker", "rerank_model", "rerank_configured",
    "embedding_base_url", "rerank_base_url",
)


def _refresh_metadata(env) -> None:
    from app import settings

    with env.app.app_context():
        snapshot = settings.snapshot()
    env.metadata.update({
        key: snapshot.get(key, env.metadata.get(key, ""))
        for key in _META_KEYS
    })
    env.metadata["rerank_configured"] = bool(
        (snapshot.get("rerank_base_url") or "").strip()
        and (snapshot.get("rerank_model") or "").strip()
    )


def run_config(name: str, overrides: dict, *, dataset: str, suite: str) -> dict:
    env_keys = (
        "MOM_DATA_DIR", "CELERY_BROKER_URL", "CELERY_RESULT_BACKEND",
        "DATABASE_URL",
    )
    original_env = {key: os.environ.get(key) for key in env_keys}
    env = bootstrap_eval_app()
    try:
        from app import settings

        config = {**DEFAULT_BASE, **overrides}
        with env.app.app_context():
            settings.save(config, user_id=env.user_id)
        _refresh_metadata(env)
        result = run_product_rag_eval(
            env,
            dataset_name=dataset,
            mode="retrieval_only",
            suite=suite,
            use_cache=False,
        )
        payload = result["payload"]
        output_name = f"rag_ablation_{name}.json"
        write_result(output_name, payload)
        records = payload.get("records") or []
        retrieval = payload.get("retrieval") or {}
        methods = {}
        for record in records:
            method = (record.get("retrieval") or {}).get("method") or {}
            for key in ("reranker",):
                value = str(method.get(key) or "none")
                methods[value] = methods.get(value, 0) + 1
        return {
            "config": name,
            "overrides": overrides,
            "settings": {
                key: config.get(key) for key in (
                    "embedding_enabled", "embedding_base_url", "embedding_model",
                    "retrieval_sparse_enabled", "retrieval_reranker",
                    "rerank_base_url", "rerank_model",
                    "retrieval_candidate_k", "retrieval_rerank_k",
                )
            },
            "retrieval": retrieval,
            "run_meta": {
                "embedding_enabled": payload.get("run_meta", {}).get("embedding_enabled"),
                "embedding_model": payload.get("run_meta", {}).get("embedding_model"),
                "retrieval_config": payload.get("run_meta", {}).get("retrieval_config"),
                "embedding_usage": payload.get("run_meta", {}).get("embedding_usage"),
                "rerank_usage": payload.get("run_meta", {}).get("rerank_usage"),
            },
            "records": len(records),
            "reranker_modes": methods,
            "output": output_name,
        }
    finally:
        env.cleanup()
        for key, value in original_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="baseline")
    parser.add_argument("--suite", default="release")
    parser.add_argument(
        "--configs",
        default="all",
        help="Comma-separated config names, or all.",
    )
    parser.add_argument("--output", default="rag_ablation_current.json")
    args = parser.parse_args()
    names = (
        list(CONFIGS) if args.configs == "all"
        else [name.strip() for name in args.configs.split(",") if name.strip()]
    )
    unknown = [name for name in names if name not in CONFIGS]
    if unknown:
        raise SystemExit(f"Unknown configs: {unknown}")
    results = []
    for name in names:
        print(f"running {name}", flush=True)
        results.append(run_config(
            name, CONFIGS[name], dataset=args.dataset, suite=args.suite,
        ))
    summary = {
        "status": "completed",
        "mode": "retrieval_only",
        "dataset": args.dataset,
        "suite": args.suite,
        "generated_at": utc_stamp(),
        "configs": results,
    }
    write_result(args.output, summary)
    print(json.dumps({
        "output": args.output,
        "results": [
            {
                "config": item["config"],
                "source_recall@5": (item["retrieval"].get("source") or {}).get("recall@5"),
                "source_mrr@10": (item["retrieval"].get("source") or {}).get("mrr@10"),
                "chunk_recall@5": (item["retrieval"].get("chunk") or {}).get("recall@5"),
                "chunk_mrr@10": (item["retrieval"].get("chunk") or {}).get("mrr@10"),
                "reranker_modes": item["reranker_modes"],
            }
            for item in results
        ],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
