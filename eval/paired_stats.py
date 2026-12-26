"""Paired comparison of current and frozen baseline evaluation results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.metrics import bootstrap_ci


def product_values(payload: dict, metric: str) -> dict[str, float]:
    values = {}
    for record in payload.get("records", []):
        generation = record.get("generation") or {}
        if metric == "answer_accuracy":
            value = 1.0 if generation.get("answer_correct") else 0.0
        elif metric in {"citation_precision", "claim_citation_precision"}:
            value = generation.get(metric)
        elif metric == "citation_precision_legacy":
            value = generation.get("citation_precision")
        elif metric == "unsupported_claim_rate":
            value = (generation.get("claims") or {}).get("unsupported_claim_rate")
        else:
            value = None
        if value is not None:
            values[record["id"]] = float(value)
    return values


def agent_values(payload: dict, metric: str = "case_pass_rate") -> dict[str, float]:
    values = {}
    for case in (payload.get("agent") or {}).get("cases", []):
        reps = case.get("repetitions") or 0
        if reps:
            values[case["id"]] = float(case.get("passes", 0) / reps)
    return values


def compare_maps(current: dict[str, float], baseline: dict[str, float]) -> dict:
    common = sorted(set(current) & set(baseline))
    differences = [current[key] - baseline[key] for key in common]
    if not common:
        return {
            "n": 0, "current_mean": None, "baseline_mean": None,
            "delta": None, "ci95": None,
        }
    return {
        "n": len(common),
        "current_mean": round(sum(current[k] for k in common) / len(common), 5),
        "baseline_mean": round(sum(baseline[k] for k in common) / len(common), 5),
        "delta": round(sum(differences) / len(differences), 5),
        "ci95": bootstrap_ci(differences),
    }


def compare_product(current: dict, baseline: dict) -> dict:
    return {
        metric: compare_maps(
            product_values(current, metric), product_values(baseline, metric),
        )
        for metric in (
            "answer_accuracy", "claim_citation_precision",
            "citation_precision_legacy", "unsupported_claim_rate",
        )
    }


def compare_agent(current: dict, baseline: dict) -> dict:
    return {
        "case_pass_rate": compare_maps(
            agent_values(current), agent_values(baseline),
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=["product", "agent"], required=True)
    parser.add_argument("--current", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    current = json.loads(Path(args.current).read_text(encoding="utf-8"))
    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    result = (
        compare_product(current, baseline) if args.kind == "product"
        else compare_agent(current, baseline)
    )
    if args.output:
        Path(args.output).write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8",
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
