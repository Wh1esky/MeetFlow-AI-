"""Run all configured-capability evaluations in one isolated evaluation app."""
from __future__ import annotations

import argparse
import json

from eval.common import RESULTS_DIR, bootstrap_eval_app, utc_stamp, write_result


def _summary(results: dict) -> dict:
    return {
        "run_at": utc_stamp(),
        "note": "Capability, RAG and tool-calling results are reported separately; they are not combined into one score.",
        "retrieval": results["retrieval"]["metrics"],
        "rag": {
            "examples_evaluated": results["rag"]["examples_evaluated"],
            "answer_accuracy": results["rag"]["answer_accuracy"],
            "citation_rate": results["rag"]["citation_rate"],
            "retrieval_positive_hit@5": results["rag"]["retrieval_positive_hit@5"],
            "errors": results["rag"]["errors"],
        },
        "tool_calling": {
            "examples_evaluated": results["tool_calling"]["examples_evaluated"],
            "selection_accuracy": results["tool_calling"]["selection_accuracy"],
            "argument_accuracy": results["tool_calling"]["argument_accuracy"],
            "errors": results["tool_calling"]["errors"],
        },
    }


def main() -> None:
    from eval.rag_eval import run_rgb_eval
    from eval.retrieval_eval import run_retrieval_eval
    from eval.tool_calling_eval import run_tool_calling_eval

    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval-limit", type=int, default=None)
    parser.add_argument("--rag-limit", type=int, default=10)
    parser.add_argument("--bfcl-limit", type=int, default=50)
    parser.add_argument("--skip-rag", action="store_true")
    parser.add_argument("--skip-tool-calling", action="store_true")
    args = parser.parse_args()

    env = bootstrap_eval_app()
    try:
        with env.app.app_context():
            results = {}
            results["retrieval"] = run_retrieval_eval(env, limit=args.retrieval_limit)
            write_result("retrieval_scifact.json", results["retrieval"])
            if not args.skip_rag:
                results["rag"] = run_rgb_eval(env, limit=args.rag_limit)
                write_result("rag_rgb.json", results["rag"])
            else:
                results["rag"] = {
                    "examples_evaluated": 0, "answer_accuracy": None,
                    "citation_rate": None, "retrieval_positive_hit@5": None,
                    "errors": None,
                }
            if not args.skip_tool_calling:
                results["tool_calling"] = run_tool_calling_eval(env, limit=args.bfcl_limit)
                write_result("tool_calling_bfcl.json", results["tool_calling"])
            else:
                results["tool_calling"] = {
                    "examples_evaluated": 0, "selection_accuracy": None,
                    "argument_accuracy": None, "errors": None,
                }
        summary = _summary(results)
        summary["environment"] = env.metadata
        safety_path = RESULTS_DIR / "safety.json"
        if safety_path.exists():
            safety = json.loads(safety_path.read_text(encoding="utf-8"))
            summary["safety"] = {
                key: safety.get(key)
                for key in ("tests_total", "tests_passed", "tests_failed", "violations", "run_at")
            }
        for official_path in sorted(RESULTS_DIR.glob("official_bfcl_*.json")):
            summary[official_path.stem] = json.loads(
                official_path.read_text(encoding="utf-8")
            )
        product_path = RESULTS_DIR / "product_agent_eval.json"
        if product_path.exists():
            product = json.loads(product_path.read_text(encoding="utf-8"))
            summary["product_agent_eval"] = {
                key: product.get(key)
                for key in (
                    "model", "run_at", "scenarios_total", "scenarios_passed",
                    "pass_rate", "tool_scenarios_total", "tool_scenarios_passed",
                    "proposal_scenarios_total", "proposal_scenarios_passed",
                    "mean_latency_ms", "note",
                )
            }
        tau2_path = RESULTS_DIR / "tau2_retail_smoke.json"
        if tau2_path.exists():
            summary["tau2_retail_smoke"] = json.loads(
                tau2_path.read_text(encoding="utf-8")
            )
        api_bank_path = RESULTS_DIR / "api_bank_l1.json"
        if api_bank_path.exists():
            api_bank = json.loads(api_bank_path.read_text(encoding="utf-8"))
            summary["api_bank_l1"] = {
                key: api_bank.get(key)
                for key in (
                    "attempted_api_calls", "evaluated_api_calls", "correct_api_calls",
                    "accuracy_evaluated", "completed", "aborted_reason",
                    "skipped_translate_dialogues", "provider_balance_errors",
                )
            }
        write_result("summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    finally:
        env.cleanup()


if __name__ == "__main__":
    main()
