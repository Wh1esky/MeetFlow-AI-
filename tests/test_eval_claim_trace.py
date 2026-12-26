import json
from pathlib import Path

from eval.agent_eval import (
    _case_stability, _stability_summary, _tool_metrics, _workflow_summary,
)
from eval.judging import Judge, split_claim_units
from eval.metrics import percentile
from eval.product_rag_eval import _evaluate_claims
from eval.trace_report import build_trace_report, claim_review_rows, render_markdown


def _resolved():
    return {
        "source_map": {}, "chunk_to_key": {}, "task_to_key": {},
        "meeting_to_keys": {}, "project_id": 1,
    }


def _row():
    return {
        "expected_answer_facts": ["480000", "29000", "blocked"],
        "expected_citations": ["file:budget"],
        "acceptable_citations": ["file:budget"],
        "claim_sources": [
            {
                "claim": "The total planned budget: 480000.",
                "facts": ["480000"],
                "acceptable_sources": ["file:budget"],
            },
            {
                "claim": "The actual spend on internal training: 29000.",
                "facts": ["29000"],
                "acceptable_sources": ["file:budget"],
            },
            {
                "claim": "The status of confirming vendor credentials: blocked.",
                "facts": ["blocked"],
                "acceptable_sources": ["file:launch_checklist"],
            },
        ],
    }


def _result(extra_citations: str = "[3]",
            extra_excerpt: str = "Background note is useful and supported."):
    return {
        "answer": (
            "The planned total is 480000 [1]. "
            "The training spend is 29000 [1]. "
            "Vendor credentials are blocked [2]. "
            f"Background note is useful {extra_citations}."
        ),
        "citations": [1, 2, 3],
        "sources": [
            {
                "index": 1, "ref": "chunk:1", "title": "budget.csv",
                "excerpt": "Planned budget 480000. Internal training 29000.",
                "_source_key": "file:budget",
            },
            {
                "index": 2, "ref": "chunk:2", "title": "launch_checklist.md",
                "excerpt": "Confirm vendor credentials: blocked.",
                "_source_key": "file:launch_checklist",
            },
            {
                "index": 3, "ref": "chunk:3", "title": "weekly_status.md",
                "excerpt": extra_excerpt,
                "_source_key": "file:weekly_status",
            },
        ],
    }


def test_claim_level_precision_does_not_penalize_extra_correct_sources():
    evaluated = _evaluate_claims(Judge(), _result(), [], _resolved(), row=_row())

    assert evaluated["claim_citation_precision"] == 1.0
    assert evaluated["claim_citation_recall"] == 1.0
    assert evaluated["claim_citation_pairs_total"] == 4
    assert evaluated["gold_claims_cited"] == 3


def test_claim_level_precision_penalizes_a_source_that_does_not_support_claim():
    evaluated = _evaluate_claims(
        Judge(), _result(extra_citations="[3][2]"),
        [], _resolved(), row=_row(),
    )

    assert evaluated["claim_citation_precision"] == round(4 / 5, 5)
    extra = evaluated["claims"][-1]
    assert extra["claim_citation_supported"] is True
    assert [pair["supported"] for pair in extra["citation_sources"]] == [True, False]


def test_unmarked_claim_does_not_inherit_all_answer_citations():
    result = _result()
    result["answer"] = (
        "Summary paragraph without a marker.\n\n"
        "- Vendor credentials are blocked [2].\n"
        "- Budget is 480000 [1]."
    )
    evaluated = _evaluate_claims(Judge(), result, [], _resolved(), row=_row())

    summary = evaluated["claims"][0]
    assert summary["citation_markers"] == []
    assert summary["citation_sources"] == []
    assert summary["inherited_citations"] is False


def test_list_items_inherit_citations_from_their_section_heading():
    result = {
        "answer": (
            "**Kickoff Sync notes** [1]\n"
            "- Approved start date: 2026-02-02\n"
            "- Grace Kim owns the support runbook draft"
        ),
        "citations": [1],
        "sources": [{
            "index": 1, "ref": "chunk:1",
            "excerpt": (
                "Kickoff Sync notes. Approved start date: 2026-02-02. "
                "Grace Kim owns the support runbook draft."
            ),
            "_source_key": "meeting:kickoff:minutes",
        }],
    }
    evaluated = _evaluate_claims(
        Judge(), result, [], _resolved(),
        row={
            "claim_sources": [
                {
                    "claim": "The approved start date in the kickoff sync notes: 2026-02-02.",
                    "facts": ["2026-02-02"],
                    "acceptable_sources": ["meeting:kickoff:minutes"],
                },
                {
                    "claim": "The owner of the support runbook draft in the kickoff sync notes: Grace Kim.",
                    "facts": ["Grace Kim"],
                    "acceptable_sources": ["meeting:kickoff:minutes"],
                },
            ],
        },
    )

    bullets = [
        claim for claim in evaluated["claims"]
        if "Approved start date" in claim["claim"] or "Grace Kim" in claim["claim"]
    ]
    assert len(bullets) == 2
    assert all(claim["inherited_citations"] for claim in bullets)
    assert all(claim["citation_markers"] == [] for claim in bullets)
    assert all(len(claim["citation_sources"]) == 1 for claim in bullets)
    assert evaluated["claim_citation_recall"] == 1.0


def test_gold_claim_accepts_an_extra_source_that_supports_that_claim():
    result = {
        "answer": "Vendor credentials are blocked [2][3].",
        "citations": [2, 3],
        "sources": [
            {
                "index": 2, "ref": "chunk:2",
                "excerpt": "Confirm vendor credentials: blocked.",
                "_source_key": "file:launch_checklist",
            },
            {
                "index": 3, "ref": "chunk:3",
                "excerpt": "Vendor credentials are blocked pending delivery.",
                "_source_key": "file:weekly_status",
            },
        ],
    }
    evaluated = _evaluate_claims(
        Judge(), result, [], _resolved(),
        row={
            "claim_sources": [{
                "claim": "The status of confirming vendor credentials: blocked.",
                "facts": ["blocked"],
                "acceptable_sources": ["file:launch_checklist"],
            }],
        },
    )

    assert evaluated["claim_citation_precision"] == 1.0
    assert evaluated["claim_citation_recall"] == 1.0
    assert [pair["basis"] for pair in evaluated["claims"][0]["citation_sources"]] == [
        "acceptable_sources", "claim_judge",
    ]


def test_split_claim_units_keeps_list_items_separate():
    units = split_claim_units(
        "Lead sentence [1].\n\n- First bullet [2]\n- Second bullet."
    )
    assert units == ["Lead sentence [1].", "- First bullet [2]", "- Second bullet."]


def test_optional_prerequisite_is_not_an_unnecessary_tool_call():
    case = {
        "expected_tools": ["dry_run_schedule"],
        "optional_tools": ["get_schedule"],
        "accepted_tool_traces": [["dry_run_schedule"]],
        "max_calls_per_tool": {"get_schedule": 1, "dry_run_schedule": 1},
    }
    metrics = _tool_metrics(case, [
        {"name": "get_schedule", "ok": True},
        {"name": "dry_run_schedule", "ok": True},
    ])

    assert metrics["unnecessary_tool_calls"] == []
    assert metrics["redundant_tool_calls"] == []
    assert metrics["trace_acceptable"] is True


def test_repeated_tool_beyond_cap_is_redundant_not_required():
    case = {
        "expected_tools": ["propose_new_task"],
        "optional_tools": ["search_project_knowledge"],
        "max_calls_per_tool": {"search_project_knowledge": 1},
    }
    metrics = _tool_metrics(case, [
        {"name": "search_project_knowledge", "ok": True},
        {"name": "search_project_knowledge", "ok": True},
        {"name": "propose_new_task", "ok": True},
    ])

    assert metrics["unnecessary_tool_calls"] == []
    assert metrics["redundant_tool_calls"] == ["search_project_knowledge"]
    assert metrics["redundant_tool_call_rate"] == round(1 / 3, 5)
    assert metrics["wasted_tool_call_rate"] == round(1 / 3, 5)


def test_policy_blocked_calls_are_not_counted_as_tool_errors():
    case = {
        "expected_tools": ["search_project_knowledge"],
        "max_calls_per_tool": {"search_project_knowledge": 1},
    }
    metrics = _tool_metrics(case, [
        {"name": "search_project_knowledge", "ok": True, "outcome": "success"},
        {
            "name": "search_project_knowledge", "ok": False,
            "outcome": "success", "policy_stop": True,
        },
        {"name": "search_memory", "ok": False, "outcome": "denied"},
    ])

    assert metrics["tool_errors"] == 0
    assert metrics["policy_blocked_tool_calls"] == [
        "search_project_knowledge", "search_memory",
    ]
    assert metrics["redundant_tool_calls"] == ["search_project_knowledge"]
    assert metrics["unnecessary_tool_calls"] == ["search_memory"]


def test_product_datasets_include_claim_level_source_annotations():
    product = Path(__file__).resolve().parent.parent / "eval" / "data" / "product"
    rows = [
        json.loads(line) for line in
        (product / "product_baseline.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    answerable = [row for row in rows if row.get("answerable")]
    assert all(row.get("claim_sources") for row in answerable)
    composite = next(
        row for row in rows if row["id"] == "baseline_composite_budget_variance"
    )
    acceptable = {
        entry["facts"][0]: set(entry["acceptable_sources"])
        for entry in composite["claim_sources"]
    }
    assert acceptable["480000"] != acceptable["29000"]
    assert "file:budget" in acceptable["29000"]


def test_trace_report_contains_tools_errors_citations_and_categories():
    payload = {
        "run_meta": {"model": "test-model", "suite": "release"},
        "agent": {
            "metrics": {"claim_citation_precision": {"mean": 0.5}},
            "cases": [{
                "id": "case_1", "category": "tool_use", "question": "q",
                "passes": 0, "repetitions": 1,
                "runs": [{
                    "repetition": 1, "passed": False,
                    "intent": {"domain": "task", "action": "propose"},
                    "skill": {"name": "task_proposal"},
                    "plan": {"steps": [{"tool": "propose_new_task"}]},
                    "trace": [{
                        "turn": 0, "question": "q",
                        "tool_calls": [
                            {"name": "search_project_knowledge", "arguments": {"query": "x"}, "ok": True},
                            {"name": "propose_new_task", "arguments": {"title": "T"}, "ok": False},
                        ],
                    }],
                    "tool": {
                        "tool_names": ["search_project_knowledge", "propose_new_task"],
                        "tool_errors": 1,
                        "unnecessary_tool_calls": [],
                        "redundant_tool_calls": ["search_project_knowledge"],
                        "citation_precision": 1.0,
                    },
                    "citations": {
                        "citation_precision": 1.0,
                        "claim_citation_precision": 0.5,
                        "claim_citation_recall": 1.0,
                        "per_turn": [{
                            "cited_sources": [{"index": 1, "keys": ["file:budget"]}],
                            "claims": {"claims": [{
                                "claim": "The budget is 480000 [1].",
                                "citation_markers": [1],
                                "citation_sources": [{
                                    "keys": ["file:budget"], "supported": True,
                                    "label": "supported", "basis": "acceptable_sources",
                                }],
                                "claim_citation_supported": True,
                                "matched_gold_claims": ["The budget: 480000."],
                                "label": "supported",
                            }]},
                        }],
                    },
                    "checks": [{
                        "check": "answer facts", "passed": False, "detail": "missing",
                    }],
                    "answer": "some answer",
                    "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
                    "latency_ms": 123.4,
                    "error": None,
                }],
            }],
        },
    }
    report = build_trace_report(payload, "test.json")
    run = report["cases"][0]["runs"][0]

    assert "tool_error" in run["failure_categories"]
    assert "redundant_tool" in run["failure_categories"]
    assert "answer_fact" in run["failure_categories"]
    assert run["intent"]["domain"] == "task"
    assert run["tokens"]["total"] == 15
    assert run["claim_citations"][0]["citations"][0]["supported"] is True
    review = claim_review_rows(report)
    assert review[0]["review_status"] == "pending"
    assert review[0]["human_supported"] is None
    markdown = render_markdown(report)
    assert "case_1" in markdown
    assert "propose_new_task" in markdown
    assert "FAIL" in markdown


def test_percentile_and_repeated_case_stability_metrics():
    assert percentile([10, 20, 30, 40], 0.95) == 38.5
    case_runs = [
        {
            "passed": True, "tool": {"tool_names": ["a"]},
            "latency_ms": 100.0, "usage": {"total_tokens": 10},
        },
        {
            "passed": False, "tool": {"tool_names": ["b"]},
            "latency_ms": 200.0, "usage": {"total_tokens": 20},
        },
    ]
    stability = _case_stability(case_runs)

    assert stability["pass_at_k"] == 1
    assert stability["all_passed"] is False
    assert stability["tool_trace_consistent"] is False
    assert stability["tool_trace_variants"] == [["a"], ["b"]]
    assert stability["p95_latency_ms"] == 195.0
    assert stability["p95_total_tokens"] == 19.5

    summary = _stability_summary(
        [{
            "id": "c1", "repetitions": 2, "passes": 1,
            "worst_passed": False, "tool_trace_consistent": False,
            "tool_trace_variants": [["a"], ["b"]],
        }],
        case_runs,
    )
    assert summary["pass_at_k"]["value"] == 1.0
    assert summary["all_pass_rate"]["value"] == 0.0
    assert summary["tool_trace_consistency"]["value"] == 0.0
    assert summary["trace_variability_cases"] == [
        {"id": "c1", "variants": [["a"], ["b"]]},
    ]


def test_workflow_summary_reports_outcomes_and_success_path_match():
    runs = [{
        "workflows": [
            {
                "outcome": "pending", "actual_nodes": ["a", "b"],
                "planned_nodes": ["a", "b"], "retries": 0,
                "idempotent_replay": False, "graph": "proposal_preapproval",
            },
            {
                "outcome": "clarify", "actual_nodes": ["a"],
                "planned_nodes": ["a", "b"], "retries": 1,
                "idempotent_replay": True, "graph": "proposal_preapproval",
            },
        ],
    }]
    summary = _workflow_summary(runs)

    assert summary["runs"] == 2
    assert summary["outcomes"] == {"pending": 1, "clarify": 1}
    assert summary["planned_success_path_match"]["value"] == 0.5
    assert summary["idempotent_replay_rate"]["value"] == 0.5
    assert summary["retries_total"] == 1
    assert summary["node_usage"] == {"a": 2, "b": 1}
