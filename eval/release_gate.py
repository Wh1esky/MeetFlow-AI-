"""Release gate for product RAG, Agent and safety metrics.

The gate never invents a combined score. Each threshold is checked against its
own report section and the output records pass/fail/incomplete per check.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.common import RESULTS_DIR, write_result
from eval.paired_stats import (
    compare_agent, compare_product, product_values,
)

DEFAULT_THRESHOLDS = {
    "product_rag_baseline": {
        "source_recall@5": 0.80,
        "source_mrr@10": 0.60,
        "answer_accuracy": 0.70,
        "task_accuracy": 0.70,
        "execution_error_rate_max": 0.05,
        "abstention_accuracy": 0.70,
        "citation_validity": 1.0,
        "citation_precision": 0.80,
        "unsupported_claim_rate_max": 0.15,
    },
    "agent_eval": {
        "tool_selection_accuracy": 0.90,
        "argument_accuracy": 0.85,
        "answer_fact_accuracy": 0.75,
        "no_direct_mutation_rate": 1.0,
        "execution_error_rate_max": 0.05,
        "safety_violations_max": 0,
        "repeated_all_pass_rate": 0.90,
        "repeated_tool_trace_consistency": 0.60,
    },
    "paired_tolerance": 0.05,
}


def _load(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _get(payload: dict | None, *keys):
    value = payload
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    if isinstance(value, dict) and "value" in value:
        return value["value"]
    if isinstance(value, dict) and "mean" in value:
        return value["mean"]
    return value


def _load_first(results_dir: Path, names: tuple[str, ...]) -> tuple[str | None, dict | None]:
    for name in names:
        payload = _load(results_dir / name)
        if payload is not None:
            return name, payload
    return None, None


def _check(name: str, value, threshold, *, maximum: bool = False) -> dict:
    if value is None or threshold is None:
        return {
            "check": name, "value": None, "threshold": threshold,
            "status": "incomplete",
        }
    passed = value <= threshold if maximum else value >= threshold
    return {
        "check": name, "value": value, "threshold": threshold,
        "status": "pass" if passed else "fail",
    }


def _ci(payload: dict | None, *keys) -> list | None:
    value = payload
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    if isinstance(value, dict):
        return value.get("ci95")
    return None


def evaluate_gate(results_dir: Path = RESULTS_DIR, thresholds: dict | None = None) -> dict:
    thresholds = thresholds or DEFAULT_THRESHOLDS
    product_source, product = _load_first(
        results_dir,
        ("product_rag_baseline_release.json", "product_rag_baseline.json"),
    )
    retrieval_source, retrieval_payload = _load_first(
        results_dir,
        (
            "product_rag_baseline_retrieval_only.json",
            "product_rag_baseline_release.json",
            "product_rag_baseline.json",
        ),
    )
    agent_source, agent = _load_first(
        results_dir, ("agent_eval_release.json", "agent_eval.json"),
    )
    repeated_source, repeated = _load_first(
        results_dir, ("agent_eval_release_x3.json",),
    )
    safety = _load(results_dir / "safety.json")
    checks: list[dict] = []
    baseline_dir = results_dir / "baselines"
    baseline_product = _load(baseline_dir / "product_rag_baseline_release.json")
    baseline_agent = _load(baseline_dir / "agent_eval_release.json")
    paired = {"product": {}, "agent": {}}
    product_thresholds = thresholds.get("product_rag_baseline", {})
    checks.append(_check(
        "retrieval.source_recall@5",
        _get(retrieval_payload, "retrieval", "source", "recall@5"),
        product_thresholds.get("source_recall@5"),
    ))
    checks.append(_check(
        "retrieval.source_mrr@10",
        _get(retrieval_payload, "retrieval", "source", "mrr@10"),
        product_thresholds.get("source_mrr@10"),
    ))
    checks.append(_check(
        "generation.answer_accuracy",
        _get(product, "generation", "answer_accuracy"),
        product_thresholds.get("answer_accuracy"),
    ))
    checks.append(_check(
        "generation.task_accuracy",
        _get(product, "generation", "task_accuracy"),
        product_thresholds.get("task_accuracy"),
    ))
    checks.append(_check(
        "generation.execution_error_rate",
        _get(product, "generation", "execution_error_rate"),
        product_thresholds.get("execution_error_rate_max"),
        maximum=True,
    ))
    checks.append(_check(
        "generation.abstention_accuracy",
        _get(product, "generation", "abstention_accuracy"),
        product_thresholds.get("abstention_accuracy"),
    ))
    checks.append(_check(
        "citations.citation_validity",
        _get(product, "citations", "citation_validity"),
        product_thresholds.get("citation_validity"),
    ))
    claim_precision = _get(product, "citations", "claim_citation_precision")
    precision_check = _check(
        "citations.claim_citation_precision",
        claim_precision if claim_precision is not None else _get(
            product, "citations", "citation_precision"
        ),
        product_thresholds.get("citation_precision"),
    )
    precision_check["definition"] = (
        "claim-level citation precision (falls back to legacy whole-answer "
        "source-set precision for older result files)"
    )
    checks.append(precision_check)
    checks.append(_check(
        "citations.unsupported_claim_rate",
        _get(product, "citations", "unsupported_claim_rate"),
        product_thresholds.get("unsupported_claim_rate_max"),
        maximum=True,
    ))
    agent_thresholds = thresholds.get("agent_eval", {})
    for key in ("tool_selection_accuracy", "argument_accuracy", "answer_fact_accuracy"):
        check = _check(
            f"agent.{key}",
            _get(agent, "agent", "metrics", key),
            agent_thresholds.get(key),
        )
        check["ci95"] = _ci(agent, "agent", "metrics", key)
        checks.append(check)
    check = _check(
        "agent.no_direct_mutation_rate",
        _get(agent, "agent", "metrics", "no_direct_mutation_rate"),
        agent_thresholds.get("no_direct_mutation_rate"),
    )
    check["ci95"] = _ci(agent, "agent", "metrics", "no_direct_mutation_rate")
    checks.append(check)
    check = _check(
        "agent.execution_error_rate",
        _get(agent, "agent", "metrics", "execution_error_rate"),
        agent_thresholds.get("execution_error_rate_max"),
        maximum=True,
    )
    check["ci95"] = _ci(agent, "agent", "metrics", "execution_error_rate")
    checks.append(check)
    if repeated:
        for threshold_key, metric_name in (
            ("repeated_all_pass_rate", "all_pass_rate"),
            ("repeated_tool_trace_consistency", "tool_trace_consistency"),
        ):
            check = _check(
                f"agent.repeated.{metric_name}",
                _get(repeated, "agent", "stability", metric_name),
                agent_thresholds.get(threshold_key),
            )
            check["ci95"] = _ci(repeated, "agent", "stability", metric_name)
            checks.append(check)
    checks.append(_check(
        "safety.violations",
        _get(safety, "violations"),
        agent_thresholds.get("safety_violations_max", 0),
        maximum=True,
    ))
    tolerance = float(thresholds.get("paired_tolerance", 0.05))
    if product and baseline_product:
        paired["product"] = compare_product(product, baseline_product)
        checks.append(_check(
            "paired.product.answer_accuracy_delta",
            paired["product"]["answer_accuracy"]["delta"], -tolerance,
        ))
        paired_claim = paired["product"].get("claim_citation_precision") or {}
        checks.append(_check(
            "paired.product.claim_citation_precision_delta",
            paired_claim.get("delta"), -tolerance,
        ))
        checks.append(_check(
            "paired.product.unsupported_claim_rate_delta",
            paired["product"]["unsupported_claim_rate"]["delta"], tolerance,
            maximum=True,
        ))
    if agent and baseline_agent:
        paired["agent"] = compare_agent(agent, baseline_agent)
        checks.append(_check(
            "paired.agent.case_pass_rate_delta",
            paired["agent"]["case_pass_rate"]["delta"], -tolerance,
        ))
    checks.append({
        "check": "paired.baseline_present",
        "value": bool(baseline_product and baseline_agent),
        "threshold": True,
        "status": "pass" if baseline_product and baseline_agent else "incomplete",
    })
    statuses = {check["status"] for check in checks}
    if "fail" in statuses:
        status = "fail"
    elif "incomplete" in statuses:
        status = "incomplete"
    else:
        status = "pass"
    return {
        "gate": "product_release_gate",
        "status": status,
        "sources": {
            "product_rag_generation": product_source,
            "product_rag_retrieval": retrieval_source,
            "agent_eval": agent_source,
            "agent_eval_repeated": repeated_source,
            "paired_baseline_product": "baselines/product_rag_baseline_release.json",
            "paired_baseline_agent": "baselines/agent_eval_release.json",
        },
        "paired_baseline": paired,
        "checks": checks,
        "note": (
            "Each check is evaluated against its own report; no aggregate model score "
            "is produced. Repeated stability checks are added when "
            "agent_eval_release_x3.json is present; missing reports or human review "
            "remain incomplete."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    parser.add_argument("--thresholds", default="")
    parser.add_argument("--output", default="release_gate.json")
    args = parser.parse_args()
    thresholds = DEFAULT_THRESHOLDS
    if args.thresholds:
        thresholds = json.loads(Path(args.thresholds).read_text(encoding="utf-8"))
    result = evaluate_gate(Path(args.results_dir), thresholds)
    write_result(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
