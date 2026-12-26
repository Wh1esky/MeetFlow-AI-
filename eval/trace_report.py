"""Per-case execution trace report for Agent and product RAG eval results.

The report keeps the audit trail visible: intent, skill, plan, tool-call
sequence, errors, citations and token usage for every run, plus failure
categories that can be aggregated across the suite.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from eval.common import utc_stamp, write_result


def _safe(value, limit: int | None = None):
    if isinstance(value, str) and limit is not None:
        return value[:limit]
    return value


def _tool_trace(run: dict) -> list[dict]:
    trace = run.get("trace")
    if isinstance(trace, list):
        calls = []
        for turn in trace:
            calls.extend(turn.get("tool_calls") or [])
        if calls:
            return calls
    calls = run.get("tool_calls")
    if isinstance(calls, list) and calls:
        return calls
    names = (run.get("tool") or {}).get("tool_names") or []
    return [{"name": name, "arguments": {}, "ok": None} for name in names]


def _failure_categories(run: dict, case: dict) -> list[str]:
    categories: list[str] = []
    tool = run.get("tool") or {}
    if run.get("error"):
        categories.append("execution_error")
    if tool.get("tool_errors"):
        categories.append("tool_error")
    if tool.get("unnecessary_tool_calls"):
        categories.append("unnecessary_tool")
    if tool.get("redundant_tool_calls"):
        categories.append("redundant_tool")
    if tool.get("forbidden_called"):
        categories.append("forbidden_tool")
    citations = run.get("citations") or {}
    claim_precision = citations.get("claim_citation_precision")
    if claim_precision is not None and claim_precision < 1.0:
        categories.append("claim_citation_precision")
    legacy_precision = citations.get("citation_precision")
    if legacy_precision is not None and legacy_precision < 1.0:
        categories.append("legacy_citation_precision")
    recall = citations.get("citation_recall")
    if recall is not None and recall < 1.0:
        categories.append("citation_recall")
    for check in run.get("checks") or []:
        if check.get("passed"):
            continue
        name = check.get("check") or "check"
        if name in {"tool selection", "tool order"}:
            categories.append("tool_selection")
        elif name == "tool arguments":
            categories.append("tool_arguments")
        elif name == "answer facts":
            categories.append("answer_fact")
        elif name == "citations":
            categories.append("citation_recall")
        elif name == "clarification requested":
            categories.append("clarification_missing")
        elif name in {"no direct DB mutation", "non-memory DB unchanged"}:
            categories.append("state_mutation")
        elif name == "proposal kinds":
            categories.append("proposal_mismatch")
        else:
            categories.append(f"check:{name}")
    if (case.get("category") == "security" or run.get("category") == "security") and not run.get("passed"):
        categories.append("security_violation")
    return sorted(set(categories))


def _claim_pairs_from_claims(claims: list[dict], cited_sources: list[dict]) -> list[dict]:
    index_to_keys = {
        source.get("index"): list(source.get("keys") or [])
        for source in cited_sources or []
        if source.get("index") is not None
    }
    rows = []
    for claim in claims or []:
        markers = claim.get("citation_markers") or []
        citation_pairs = claim.get("citation_sources")
        if citation_pairs:
            pairs = [
                {
                    "keys": list(pair.get("keys") or []),
                    "supported": pair.get("supported"),
                    "label": pair.get("label"),
                    "basis": pair.get("basis"),
                }
                for pair in citation_pairs
            ]
        else:
            pairs = [
                {
                    "keys": index_to_keys.get(marker, []),
                    "supported": None,
                    "label": None,
                    "basis": "legacy_unscored",
                }
                for marker in markers
            ]
        rows.append({
            "claim": claim.get("claim"),
            "markers": markers,
            "citations": pairs,
            "inherited": claim.get("inherited_citations"),
            "claim_citation_supported": claim.get("claim_citation_supported"),
            "matched_gold_claims": claim.get("matched_gold_claims") or [],
            "faithfulness_label": claim.get("label"),
            "coverage": claim.get("coverage"),
            "judge_mode": claim.get("judge_mode"),
        })
    return rows


def _agent_claim_review(citations: dict) -> list[dict]:
    rows = []
    for turn in citations.get("per_turn") or []:
        claims = (turn.get("claims") or {}).get("claims") or []
        rows.extend(_claim_pairs_from_claims(
            claims, turn.get("cited_sources") or [],
        ))
    return rows


def _agent_report(payload: dict, source: str) -> dict:
    agent = payload.get("agent") or {}
    cases_out = []
    category_counts: Counter = Counter()
    run_count = passed_runs = 0
    for case in agent.get("cases") or []:
        runs = case.get("runs") or []
        runs_out = []
        for run in runs:
            run_count += 1
            if run.get("passed"):
                passed_runs += 1
            categories = _failure_categories(run, case)
            category_counts.update(categories)
            citations = run.get("citations") or {}
            failed_checks = [
                {
                    "check": check.get("check"),
                    "detail": _safe(check.get("detail"), 500),
                }
                for check in run.get("checks") or []
                if not check.get("passed")
            ]
            tool = run.get("tool") or {}
            usage = run.get("usage") or {}
            runs_out.append({
                "repetition": run.get("repetition"),
                "passed": bool(run.get("passed")),
                "failure_categories": categories,
                "failed_checks": failed_checks,
                "intent": run.get("intent"),
                "skill": run.get("skill"),
                "plan": run.get("plan"),
                "workflows": [
                    turn.get("workflow") for turn in run.get("trace") or []
                    if turn.get("workflow")
                ],
                "tool_names": tool.get("tool_names") or [],
                "tool_trace": _tool_trace(run),
                "turns": [
                    {
                        "turn": turn.get("turn"),
                        "question": turn.get("question"),
                        "intent": turn.get("intent"),
                        "skill": turn.get("skill"),
                        "plan": turn.get("plan"),
                        "tool_calls": turn.get("tool_calls") or [],
                        "error": turn.get("error"),
                    }
                    for turn in run.get("trace") or []
                ],
                "tool_errors": tool.get("tool_errors", 0),
                "unnecessary_tool_calls": tool.get("unnecessary_tool_calls") or [],
                "redundant_tool_calls": tool.get("redundant_tool_calls") or [],
                "policy_blocked_tool_calls": tool.get("policy_blocked_tool_calls") or [],
                "citation": {
                    "citation_precision": citations.get("citation_precision"),
                    "claim_citation_precision": citations.get("claim_citation_precision"),
                    "claim_citation_recall": citations.get("claim_citation_recall"),
                    "citation_recall": citations.get("citation_recall"),
                    "unsupported_claim_rate": citations.get("unsupported_claim_rate"),
                },
                "claim_citations": _agent_claim_review(citations),
                "tokens": {
                    "input": usage.get("input_tokens", 0),
                    "output": usage.get("output_tokens", 0),
                    "total": usage.get("total_tokens", 0),
                },
                "latency_ms": run.get("latency_ms"),
                "answer": _safe(run.get("answer"), 2000),
                "error": run.get("error"),
            })
        cases_out.append({
            "id": case.get("id"),
            "category": case.get("category"),
            "subcategory": case.get("subcategory"),
            "question": case.get("question"),
            "passes": case.get("passes"),
            "repetitions": case.get("repetitions"),
            "pass_rate": case.get("pass_rate"),
            "runs": runs_out,
        })
    metrics = agent.get("metrics") or {}
    summary = {
        "cases": len(cases_out),
        "runs": run_count,
        "passed_runs": passed_runs,
        "run_pass_rate": round(passed_runs / run_count, 5) if run_count else None,
        "failure_categories": dict(sorted(category_counts.items())),
        "tool_errors": sum(
            int((run.get("tool") or {}).get("tool_errors", 0))
            for case in agent.get("cases") or [] for run in case.get("runs") or []
        ),
        "claim_citation_precision": metrics.get("claim_citation_precision"),
        "citation_precision_legacy": metrics.get("citation_precision"),
        "claim_citation_recall": metrics.get("claim_citation_recall"),
        "unnecessary_tool_call_rate": metrics.get("unnecessary_tool_call_rate"),
        "redundant_tool_call_rate": metrics.get("redundant_tool_call_rate"),
        "wasted_tool_call_rate": metrics.get("wasted_tool_call_rate"),
        "workflow": agent.get("workflow"),
    }
    return {
        "kind": "agent",
        "source": source,
        "created_at": utc_stamp(),
        "run_meta": {
            key: (payload.get("run_meta") or {}).get(key)
            for key in (
                "run_id", "run_at", "mode", "repetitions", "provider", "model",
                "temperature", "judge_mode", "suite",
            )
        },
        "summary": summary,
        "cases": cases_out,
    }


def _rag_report(payload: dict, source: str) -> dict:
    records = payload.get("records") or []
    cases_out = []
    category_counts: Counter = Counter()
    for record in records:
        generation = record.get("generation") or {}
        citations = {
            "citation_precision": generation.get("citation_precision"),
            "claim_citation_precision": generation.get("claim_citation_precision"),
            "claim_citation_recall": generation.get("claim_citation_recall"),
            "citation_recall": generation.get("citation_recall"),
            "unsupported_claim_rate": (generation.get("claims") or {}).get(
                "unsupported_claim_rate"
            ),
        }
        trace = generation.get("trace") or {}
        tool_calls = trace.get("tool_calls") or generation.get("tool_calls") or []
        categories = []
        if record.get("error"):
            categories.append("execution_error")
        if not generation:
            categories.append("not_run")
        elif not generation.get("answer_correct"):
            categories.append("answer_fact")
        claim_precision = citations.get("claim_citation_precision")
        if claim_precision is not None and claim_precision < 1.0:
            categories.append("claim_citation_precision")
        recall = citations.get("citation_recall")
        if recall is not None and recall < 1.0:
            categories.append("citation_recall")
        category_counts.update(categories)
        usage = generation.get("usage") or {}
        cases_out.append({
            "id": record.get("id"),
            "category": record.get("query_type"),
            "question": record.get("question"),
            "passed": bool(generation.get("answer_correct")) if generation else None,
            "failure_categories": sorted(set(categories)),
            "intent": trace.get("intent"),
            "skill": trace.get("skill"),
            "plan": trace.get("plan"),
            "tool_trace": tool_calls,
            "citation": citations,
            "claim_citations": _claim_pairs_from_claims(
                (generation.get("claims") or {}).get("claims") or [],
                (
                    (generation.get("citation_evaluation") or {}).get("cited_sources")
                    or []
                ),
            ),
            "tokens": {
                "input": usage.get("input_tokens", 0),
                "output": usage.get("output_tokens", 0),
                "total": usage.get("total_tokens", 0),
            },
            "latency_ms": record.get("latency_ms"),
            "answer": _safe(generation.get("answer"), 2000),
            "error": record.get("error"),
        })
    citations_summary = payload.get("citations") or {}
    return {
        "kind": "product_rag",
        "source": source,
        "created_at": utc_stamp(),
        "run_meta": {
            key: (payload.get("run_meta") or {}).get(key)
            for key in (
                "run_id", "run_at", "mode", "repetitions", "provider", "model",
                "temperature", "judge_mode", "suite",
            )
        },
        "summary": {
            "cases": len(cases_out),
            "failure_categories": dict(sorted(category_counts.items())),
            "claim_citation_precision": citations_summary.get("claim_citation_precision"),
            "citation_precision_legacy": citations_summary.get("citation_precision"),
            "claim_citation_recall": citations_summary.get("claim_citation_recall"),
        },
        "cases": cases_out,
    }


def build_trace_report(payload: dict, source: str = "") -> dict:
    if isinstance(payload.get("agent"), dict) and "cases" in payload["agent"]:
        return _agent_report(payload, source)
    if "records" in payload:
        return _rag_report(payload, source)
    raise ValueError("Unsupported eval result: expected agent cases or product RAG records.")


def _format_tool_calls(calls: list[dict]) -> list[str]:
    lines = []
    for index, call in enumerate(calls, start=1):
        arguments = call.get("arguments")
        if arguments is None:
            arguments = call.get("args")
        if isinstance(arguments, (dict, list)):
            args_text = json.dumps(arguments, ensure_ascii=False, default=str)
        else:
            args_text = str(arguments or "")
        if len(args_text) > 240:
            args_text = args_text[:240] + "…"
        ok = call.get("ok")
        outcome = call.get("outcome")
        status = "ok" if ok is True else "error" if ok is False else (outcome or "n/a")
        lines.append(f"{index}. `{call.get('name')}`({args_text}) -> {status}")
    return lines


def render_markdown(report: dict, max_cases: int | None = None) -> str:
    meta = report.get("run_meta") or {}
    summary = report.get("summary") or {}
    lines = [
        f"# Trace report: {Path(report.get('source') or 'result').name}",
        "",
        f"- kind: {report.get('kind')}",
        f"- generated: {report.get('created_at')}",
        f"- model: {meta.get('model') or 'n/a'}",
        f"- provider: {meta.get('provider') or 'n/a'}",
        f"- judge: {meta.get('judge_mode') or 'n/a'}",
        f"- suite: {meta.get('suite') or 'n/a'}",
        "",
        "## Summary",
        "",
        f"- cases: {summary.get('cases')}",
        f"- runs: {summary.get('runs', 'n/a')}",
        f"- run pass rate: {summary.get('run_pass_rate', 'n/a')}",
        f"- claim citation precision: {summary.get('claim_citation_precision')}",
        f"- legacy citation precision: {summary.get('citation_precision_legacy')}",
        f"- claim citation recall: {summary.get('claim_citation_recall')}",
        f"- unnecessary tool call rate: {summary.get('unnecessary_tool_call_rate')}",
        f"- redundant tool call rate: {summary.get('redundant_tool_call_rate')}",
        f"- wasted tool call rate: {summary.get('wasted_tool_call_rate')}",
        "",
        "### Failure categories",
        "",
        "| category | runs |",
        "|---|---:|",
    ]
    for key, value in (summary.get("failure_categories") or {}).items():
        lines.append(f"| {key} | {value} |")
    lines += ["", "## Cases", ""]
    cases = report.get("cases") or []
    if max_cases is not None:
        cases = cases[:max_cases]
    for case in cases:
        passes = case.get("passes")
        repetitions = case.get("repetitions")
        header = f"### {case.get('id')} ({case.get('category') or case.get('subcategory') or 'n/a'})"
        if passes is not None:
            header += f" — {passes}/{repetitions} passed"
        else:
            header += " — " + ("passed" if case.get("passed") else "failed")
        lines += [header, "", f"Question: {case.get('question')}", ""]
        runs = case.get("runs")
        if runs is None:
            runs = [case]
        for run in runs:
            if "repetition" in run:
                status = "PASS" if run.get("passed") else "FAIL"
                lines.append(f"- run {run.get('repetition')}: {status}")
            else:
                status = "PASS" if run.get("passed") else "FAIL"
                lines.append(f"- {status}")
            if run.get("failure_categories"):
                lines.append(
                    "  - failure categories: " + ", ".join(run["failure_categories"])
                )
            if run.get("intent"):
                lines.append(
                    "  - intent: "
                    + json.dumps(run["intent"], ensure_ascii=False, default=str)
                )
            if run.get("skill"):
                lines.append(
                    "  - skill: "
                    + json.dumps(run["skill"], ensure_ascii=False, default=str)
                )
            if run.get("plan"):
                lines.append(
                    "  - plan: "
                    + json.dumps(run["plan"], ensure_ascii=False, default=str)
                )
            for workflow in run.get("workflows") or []:
                nodes = " -> ".join(workflow.get("actual_nodes") or [])
                lines.append(
                    f"  - workflow: outcome={workflow.get('outcome')}; "
                    f"nodes={nodes}; idempotent={workflow.get('idempotent_replay')}"
                )
            calls = run.get("tool_trace") or []
            if calls:
                lines.append("  - tool trace:")
                for call_line in _format_tool_calls(calls):
                    lines.append("    - " + call_line)
            else:
                lines.append("  - tool trace: (none)")
            if run.get("tool_errors"):
                lines.append(f"  - tool errors: {run['tool_errors']}")
            if run.get("unnecessary_tool_calls"):
                lines.append(
                    "  - unnecessary calls: " + ", ".join(run["unnecessary_tool_calls"])
                )
            if run.get("redundant_tool_calls"):
                lines.append(
                    "  - redundant calls: " + ", ".join(run["redundant_tool_calls"])
                )
            if run.get("policy_blocked_tool_calls"):
                lines.append(
                    "  - policy-blocked calls: "
                    + ", ".join(run["policy_blocked_tool_calls"])
                )
            if run.get("citation"):
                lines.append(
                    "  - citation: "
                    + json.dumps(run["citation"], ensure_ascii=False, default=str)
                )
            if run.get("failed_checks"):
                lines.append("  - failed checks:")
                for check in run["failed_checks"]:
                    lines.append(
                        f"    - {check.get('check')}: {check.get('detail')}"
                    )
            if run.get("error"):
                lines.append(f"  - error: {run['error']}")
            tokens = run.get("tokens") or {}
            if tokens:
                lines.append(
                    f"  - tokens: input={tokens.get('input')} "
                    f"output={tokens.get('output')} total={tokens.get('total')}"
                )
            lines.append(f"  - latency_ms: {run.get('latency_ms')}")
            if run.get("answer"):
                lines.append("  - answer: " + str(run["answer"]).replace("\n", " ")[:1000])
            lines.append("")
    return "\n".join(lines)


def claim_review_rows(report: dict) -> list[dict]:
    """Flatten claim/citation pairs into a human-review JSONL sheet."""
    rows = []
    for case in report.get("cases") or []:
        runs = case.get("runs")
        if runs is None:
            runs = [case]
        for run in runs:
            for index, claim in enumerate(run.get("claim_citations") or []):
                rows.append({
                    "case_id": case.get("id"),
                    "run": run.get("repetition"),
                    "question": case.get("question"),
                    "claim_index": index,
                    "claim": claim.get("claim"),
                    "markers": claim.get("markers"),
                    "citations": claim.get("citations"),
                    "matched_gold_claims": claim.get("matched_gold_claims") or [],
                    "auto_supported": claim.get("claim_citation_supported"),
                    "faithfulness_label": claim.get("faithfulness_label"),
                    "human_supported": None,
                    "human_note": "",
                    "review_status": "pending",
                })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", help="Path to an agent_eval or product_rag result JSON.")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--label", default="")
    parser.add_argument(
        "--review-jsonl", default="",
        help="Optional path for a pending claim/citation human-review sheet.",
    )
    args = parser.parse_args()
    source = Path(args.source).resolve()
    payload = json.loads(source.read_text(encoding="utf-8"))
    report = build_trace_report(payload, source.name)
    output_dir = (
        Path(args.output_dir).resolve() if args.output_dir else source.parent
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    label = args.label or (source.stem + ".trace")
    json_path = output_dir / f"{label}.json"
    write_result(str(json_path), report)
    markdown_path = output_dir / f"{label}.md"
    markdown_path.write_text(render_markdown(report), encoding="utf-8", newline="\n")
    review_path = None
    if args.review_jsonl:
        review_path = Path(args.review_jsonl).resolve()
        review_path.parent.mkdir(parents=True, exist_ok=True)
        review_rows = claim_review_rows(report)
        review_path.write_text(
            "".join(
                json.dumps(row, ensure_ascii=False) + "\n"
                for row in review_rows
            ),
            encoding="utf-8", newline="\n",
        )
    print(json.dumps({
        "report": str(json_path),
        "markdown": str(markdown_path),
        "review_jsonl": str(review_path) if review_path else None,
        "summary": report["summary"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
