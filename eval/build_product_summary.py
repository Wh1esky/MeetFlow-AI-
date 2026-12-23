"""Build a unified, non-aggregated product evaluation summary.

Public SciFact/RGB/BFCL reports remain in their own files. This summary keeps
product retrieval, generation, citations, Agent tool use, safety and human
review separate and explicitly marks missing sections.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.common import RESULTS_DIR, utc_stamp, write_result
from eval.schema import SCHEMA_VERSION


def _load(name: str) -> dict | None:
    path = RESULTS_DIR / name
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _section(result: dict | None, *keys):
    if not result:
        return None
    value = result
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def build() -> dict:
    baseline = _load("product_rag_baseline_release.json") or _load("product_rag_baseline.json")
    derived = _load("product_rag_derived.json")
    holdout = _load("product_rag_wording_holdout.json")
    audit = _load("product_rag_faithfulness_audit.json")
    agent = _load("agent_eval_release.json") or _load("agent_eval.json")
    safety = _load("safety.json")
    release = _load("release_gate.json")
    scifact = _load("retrieval_scifact.json")
    environment = (
        (baseline or {}).get("environment")
        or (agent or {}).get("environment")
        or (scifact or {}).get("environment")
        or {}
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "run_meta": {
            "run_at": utc_stamp(),
            "harness_version": SCHEMA_VERSION,
            "note": (
                "No aggregate score. Public benchmark, product-domain RAG, Agent "
                "tool/action, safety and human review sections are separate."
            ),
        },
        "dataset": {
            "baseline": (baseline or {}).get("dataset"),
            "derived": (derived or {}).get("dataset"),
            "wording_holdout": (holdout or {}).get("dataset"),
            "faithfulness_audit": (audit or {}).get("dataset"),
            "agent_cases": (agent or {}).get("dataset"),
        },
        "environment": environment,
        "retrieval": {
            "scifact_reference": _section(scifact, "retrieval"),
            "product_baseline": _section(baseline, "retrieval"),
            "product_derived": _section(derived, "retrieval"),
            "product_wording_holdout": _section(holdout, "retrieval"),
        },
        "generation": {
            "product_rag_baseline": _section(baseline, "generation"),
            "product_rag_derived": _section(derived, "generation"),
            "product_rag_wording_holdout": _section(holdout, "generation"),
            "agent_answer": _section(agent, "generation"),
        },
        "citations": {
            "product_rag_baseline": _section(baseline, "citations"),
            "product_rag_derived": _section(derived, "citations"),
            "product_rag_wording_holdout": _section(holdout, "citations"),
            "agent_answer": _section(agent, "citations"),
        },
        "agent": {
            "tool_use": _section(agent, "agent", "metrics"),
            "cases": _section(agent, "agent", "cases"),
            "failures": _section(agent, "failures"),
        },
        "safety": {
            "automated_suite": safety,
            "agent_security": _section(agent, "safety"),
        },
        "failures": {
            "product_rag_baseline": _section(baseline, "failures"),
            "product_rag_derived": _section(derived, "failures"),
            "product_rag_wording_holdout": _section(holdout, "failures"),
            "agent": _section(agent, "failures"),
        },
        "human_review": {
            "status": "seeded_pending_human_review",
            "product_rag": _section(baseline, "human_review"),
            "agent": _section(agent, "human_review"),
            "faithfulness_audit": _section(audit, "human_review"),
            "note": "Human faithfulness scores remain unreported until the audit is reviewed.",
        },
        "release_gate": release,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="product_summary.json")
    args = parser.parse_args()
    summary = build()
    write_result(args.output, summary)
    print(json.dumps({
        "output": args.output,
        "schema_version": summary["schema_version"],
        "release_gate": (summary.get("release_gate") or {}).get("status"),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
