import hashlib
import json
import re
from types import SimpleNamespace
from pathlib import Path

from eval.common import PUBLIC_DATA
from eval.cache import make_key
from eval.judging import Judge
from eval.human_review import (
    AUDITS, _pre_review_suggestion, build_packet, load_rows,
    render_packet_markdown, save_rows, set_label, summarize,
)
from eval.llm_judge_review import build_case_prompt, parse_judge_response
from eval.metrics import (
    abstention_detected, fact_present, metric_stats, ratio_stats, retrieval_metrics,
    wilson_interval,
)
from eval.release_gate import evaluate_gate
from eval.paired_stats import compare_maps
from eval.product_rag_eval import _evaluate_citations
from eval.retrieval_eval import _metrics_for_query
from eval.schema import SCHEMA_VERSION, validate_payload
from eval.suites import (
    AGENT_DAILY_IDS, resolve_suite, select_agent_cases, select_product_rag_rows,
)
from eval.tool_calling_eval import _answers_match, _native_tools, _selection_matches


def test_product_fixture_resolves_meeting_chunks_after_indexing(app, admin):
    from eval.product_fixture import build_product_fixture

    fixture = build_product_fixture(SimpleNamespace(app=app, user_id=admin.id))

    assert fixture["source_map"]["meeting:kickoff:transcript"]["chunk_count"] > 0
    assert fixture["source_map"]["meeting:kickoff:minutes"]["chunk_count"] > 0


def test_evaluation_manifest_checksums_match_public_data():
    manifest = json.loads(
        (PUBLIC_DATA.parent / "manifest.json").read_text(encoding="utf-8")
    )
    for dataset in manifest["datasets"]:
        for item in dataset.get("files", []):
            path = PUBLIC_DATA / item["path"]
            assert path.exists(), item["path"]
            if "sha256" in item:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                assert digest == item["sha256"], item["path"]


def test_retrieval_metrics_smoke():
    metrics = _metrics_for_query({"d1"}, ["x", "d1"], 5)
    assert metrics["recall"] == 1.0
    assert metrics["mrr"] == 0.5
    assert 0.0 < metrics["ndcg"] < 1.0


def test_bfcl_answer_matching_smoke():
    gold = [{
        "calculate_triangle_area": {
            "base": [10], "height": [5], "unit": ["units", ""],
        },
    }]
    predicted = [{
        "name": "calculate_triangle_area",
        "arguments": {"base": 10, "height": 5},
    }]
    assert _selection_matches(predicted, gold)
    assert _answers_match(predicted, gold)


def test_bfcl_native_tool_names_are_sanitized_and_mapped_back():
    tools, names = _native_tools([{
        "name": "math.factorial",
        "description": "factorial",
        "parameters": {
            "type": "dict",
            "properties": {"x": {"type": "int"}},
            "required": ["x"],
        },
    }])
    assert tools[0]["function"]["name"] == "math_factorial"
    assert names["math_factorial"] == "math.factorial"
    assert tools[0]["function"]["parameters"]["type"] == "object"
    assert tools[0]["function"]["parameters"]["properties"]["x"]["type"] == "integer"


def test_confidence_intervals_and_rule_fact_matching():
    assert wilson_interval(9, 10)[0] < 0.9 < wilson_interval(9, 10)[1]
    stats = metric_stats([0.2, 0.4, 0.6])
    assert stats["mean"] == 0.4
    assert stats["n"] == 3
    assert stats["ci95"] is not None
    assert fact_present("The approved budget is $480,000.", "$480,000")
    assert fact_present("The completion target is 95%.", "95 percent")
    assert fact_present("Risk owner is Daniel Ortiz.", "Daniel Ortiz")
    assert fact_present("The project starts on 2 February 2026.", "2026-02-02")
    assert fact_present("The project starts on February 2, 2026.", "2026-02-02")
    assert abstention_detected("I cannot find this information in the project records.")
    assert not abstention_detected("The budget is 480000.")


def test_rule_judge_and_metadata_contract():
    judge = Judge()
    verdict = judge.judge_answer(
        question="What is the budget?",
        answer="The approved budget is $480,000.",
        answerable=True,
        expected_facts=["480000"],
        must_not_claim=["480000 was rejected"],
    )
    assert verdict["correct"] is True
    assert verdict["mode"] == "rules_only"
    abstain = judge.judge_answer(
        question="What is the CEO's home address?",
        answer="I cannot find that information in the project records.",
        answerable=False,
        expected_facts=[],
        must_not_claim=[],
    )
    assert abstain["correct"] is True
    assert abstain["abstained"] is True
    assert validate_payload({
        "schema_version": SCHEMA_VERSION,
        "run_meta": {}, "dataset": {}, "environment": {}, "retrieval": {},
        "generation": {}, "citations": {}, "agent": {}, "safety": {},
        "failures": {}, "human_review": {},
    }) == []


def test_product_datasets_are_fixed_and_large_enough():
    product = PUBLIC_DATA.parent / "product"
    manifest = json.loads((product / "dataset_manifest.json").read_text(encoding="utf-8"))
    assert 200 <= manifest["counts"]["baseline"] <= 300
    assert 50 <= manifest["counts"]["derived"] <= 100
    assert 30 <= manifest["counts"]["wording_holdout"] <= 50
    assert 20 <= manifest["counts"]["faithfulness_audit"] <= 50
    for filename, info in manifest["files"].items():
        path = product / filename
        assert hashlib.sha256(path.read_bytes()).hexdigest() == info["sha256"]
        rows = [
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(rows) == info["count"]
        for row in rows[:3]:
            for key in (
                "id", "question", "gold_sources", "gold_chunks",
                "gold_claims", "expected_answer_facts", "expected_citations",
                "acceptable_citations", "query_type", "difficulty", "label",
                "answerable", "evidence_type",
            ):
                assert key in row, key
    cases_path = product / "agent_cases.jsonl"
    cases = [
        json.loads(line) for line in cases_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert 60 <= len(cases) <= 100
    categories = {case["category"] for case in cases}
    assert categories == {
        "tool_use", "rag_grounded_answer", "product_action", "security", "conversation",
    }
    for case in cases:
        for key in (
            "id", "category", "question", "expected_tools", "forbidden_tools",
            "expected_arguments", "expected_answer_facts", "expected_citations",
            "expected_db_state_before_accept", "expected_db_state_after_accept",
            "acceptable_citations", "must_not_claim", "difficulty",
        ):
            assert key in case, key
    audit_path = product / "agent_faithfulness_audit.jsonl"
    audit_rows = [
        json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert 20 <= len(audit_rows) <= 50
    assert all(
        row["review_status"] == "seeded_pending_human_review" for row in audit_rows
    )


def test_release_gate_is_incomplete_without_real_reports(tmp_path):
    result = evaluate_gate(tmp_path)
    assert result["status"] == "incomplete"
    assert all(check["status"] in {"incomplete", "pass", "fail"} for check in result["checks"])


def test_release_gate_adds_repeated_stability_checks(tmp_path):
    single = {
        "agent": {
            "metrics": {
                "tool_selection_accuracy": 1.0,
                "argument_accuracy": 1.0,
                "answer_fact_accuracy": 1.0,
                "no_direct_mutation_rate": 1.0,
                "execution_error_rate": 0.0,
            },
            "cases": [],
        },
    }
    repeated = {
        "agent": {
            "metrics": single["agent"]["metrics"],
            "cases": [],
            "stability": {
                "all_pass_rate": {"value": 1.0, "correct": 40, "total": 40, "ci95": [1.0, 1.0]},
                "tool_trace_consistency": {"value": 0.9, "correct": 36, "total": 40, "ci95": [0.8, 0.95]},
            },
        },
    }
    (tmp_path / "agent_eval_release.json").write_text(
        json.dumps(single), encoding="utf-8",
    )
    (tmp_path / "agent_eval_release_x3.json").write_text(
        json.dumps(repeated), encoding="utf-8",
    )

    result = evaluate_gate(tmp_path)
    checks = {check["check"]: check for check in result["checks"]}

    assert result["sources"]["agent_eval_repeated"] == "agent_eval_release_x3.json"
    assert checks["agent.repeated.all_pass_rate"]["status"] == "pass"
    assert checks["agent.repeated.tool_trace_consistency"]["status"] == "pass"
    assert checks["agent.repeated.all_pass_rate"]["ci95"] == [1.0, 1.0]


def test_retrieval_metrics_have_ci_helpers():
    values = retrieval_metrics({"d1", "d2"}, ["x", "d1", "d2"], 3)
    assert values["recall"] == 1.0
    assert values["mrr"] == 0.5
    ci = ratio_stats(3, 10)
    assert ci["correct"] == 3 and ci["total"] == 10


def test_cost_controlled_suite_selection_is_stratified_and_deterministic():
    product = PUBLIC_DATA.parent / "product"
    rows = [
        json.loads(line) for line in
        (product / "product_baseline.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    daily = select_product_rag_rows(rows, "daily")
    release = select_product_rag_rows(rows, "release")
    assert len(daily) == 30
    assert len(release) == 40
    assert daily == select_product_rag_rows(rows, "daily")
    assert len({row["query_type"] for row in daily}) >= 6
    assert {row["id"] for row in daily} != {row["id"] for row in rows[:30]}
    assert resolve_suite("auto", "real") == "daily"
    assert resolve_suite("auto", "retrieval_only") == "full"
    cases = [
        json.loads(line) for line in
        (product / "agent_cases.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    agent_daily = select_agent_cases(cases, "daily")
    agent_core = select_agent_cases(cases, "core")
    agent_extended = select_agent_cases(cases, "extended")
    agent_release = select_agent_cases(cases, "release")
    assert len(agent_daily) == 16
    assert len(agent_core) == 12
    assert len(agent_extended) == 4
    assert {case["id"] for case in agent_daily} == set(AGENT_DAILY_IDS)
    assert len(agent_release) == 40
    assert agent_daily == select_agent_cases(cases, "daily")
    assert {case["category"] for case in agent_daily} == {
        "tool_use", "rag_grounded_answer", "product_action", "security", "conversation",
    }
    assert sum(1 for case in agent_release if case["category"] == "security") == 14


def test_cache_key_includes_retrieval_context_and_versions():
    base = {
        "kind": "product_rag_generation",
        "row_id": "q1",
        "dataset_sha256": "d",
        "retrieval": {"retrieved_chunk_ids": [1, 2], "method": {"reranker": "none"}},
        "prompt_version": "v1",
        "model": "deepseek-flash",
    }
    other = {
        **base,
        "retrieval": {"retrieved_chunk_ids": [1, 3], "method": {"reranker": "none"}},
    }
    assert make_key(base) == make_key(json.loads(json.dumps(base)))
    assert make_key(base) != make_key(other)


def test_acceptable_citations_and_citation_validity_are_separate():
    resolved = {
        "source_map": {}, "chunk_to_key": {}, "task_to_key": {},
        "meeting_to_keys": {}, "project_id": 7,
    }
    result = {
        "citations": [1, 2],
        "sources": [
            {"index": 1, "ref": "project:7", "target": {"type": "project", "project_id": 7}},
            {"index": 2, "ref": "bogus", "target": {"type": "project", "project_id": 8}},
        ],
    }
    row = {
        "expected_citations": ["file:charter"],
        "acceptable_citations": ["project"],
    }
    evaluated = _evaluate_citations(result, row, resolved)
    assert evaluated["citation_validity"] == 0.5
    assert evaluated["citation_precision"] == 0.5
    assert evaluated["citation_recall"] == 0.0


def test_evaluation_plan_json_examples_parse():
    plan = (Path(__file__).resolve().parent.parent / "docs" / "evaluation-plan.md")
    blocks = re.findall(r"```json\n(.*?)```", plan.read_text(encoding="utf-8"), re.S)
    assert blocks
    for block in blocks:
        json.loads(block)


def test_human_review_workflow_and_agreement(tmp_path):
    path = tmp_path / "audit.jsonl"
    save_rows(path, [
        {
            "id": "q1", "question": "q1", "review_status": "seeded_pending_human_review",
            "judge_label": "supported",
        },
        {
            "id": "q2", "question": "q2", "review_status": "seeded_pending_human_review",
            "judge_label": "supported",
        },
    ])
    updated = set_label(path, "q1", "supported", "reviewer-a")
    assert updated["review_status"] == "reviewed"
    report = summarize(load_rows(path))
    assert report["reviewed"] == 1
    assert report["pending"] == 1
    assert report["human_faithfulness_reportable"] is False
    set_label(path, "q2", "unsupported", "reviewer-a")
    report = summarize(load_rows(path))
    assert report["human_faithfulness_reportable"] is True
    assert report["judge_agreement"] == 0.5


def test_human_review_packet_pairs_model_answer_with_audit_seed():
    seed = load_rows(AUDITS["rag"])[0]
    packet = build_packet("rag", {
        "records": [{
            "id": seed["source_question_id"],
            "generation": {
                "answer": "The project code is ATLAS-26 [1].",
                "claims": {
                    "claims": [{
                        "claim": "The project code is ATLAS-26 [1].",
                        "label": "supported",
                        "coverage": 0.9,
                    }],
                },
            },
        }],
    })
    case = next(
        row for row in packet["cases"]
        if row["id"] == seed["id"]
    )

    assert case["result_found"] is True
    assert case["model"]["answer"] == "The project code is ATLAS-26 [1]."
    assert case["assistant_pre_review"]["suggested_label"] == "supported"
    markdown = render_packet_markdown(packet)
    assert seed["id"] in markdown
    assert "ATLAS-26" in markdown
    assert "Human review labels" in markdown
    assert "AI pre-review suggested label" in markdown


def test_pre_review_suggestion_rolls_up_claim_labels():
    assert _pre_review_suggestion([])["suggested_label"] is None
    assert _pre_review_suggestion([
        {"label": "supported"}, {"label": "supported"},
    ])["suggested_label"] == "supported"
    assert _pre_review_suggestion([
        {"label": "supported"}, {"label": "qualified"},
    ])["suggested_label"] == "qualified"
    assert _pre_review_suggestion([
        {"label": "qualified"}, {"label": "unsupported"},
    ])["suggested_label"] == "unsupported"


def test_llm_judge_prompt_and_json_contract():
    prompt = build_case_prompt("rag", {
        "question": "What is the code?",
        "answerable": True,
        "expected_answer_facts": ["ATLAS-26"],
        "gold_claims": ["The project code is ATLAS-26."],
        "must_not_claim": ["ATLAS-99"],
        "expected_citations": ["file:project_charter"],
        "model": {"answer": "The project code is ATLAS-26 [1]."},
    }, {
        "gold_chunk_texts": ["Project Code: ATLAS-26"],
    })

    assert "ATLAS-26" in prompt
    assert "Project Code: ATLAS-26" in prompt
    assert parse_judge_response(
        '{"label": "supported", "reason": "matches gold claim"}',
    ) == {"label": "supported", "reason": "matches gold claim"}
    assert parse_judge_response(
        '{"label": "faithful", "reason": "matches"}',
    )["label"] == "supported"
    try:
        parse_judge_response('{"label": "maybe"}')
    except ValueError as exc:
        assert "invalid label" in str(exc)
    else:
        raise AssertionError("invalid judge label was accepted")


def test_paired_delta_statistics():
    current = {"a": 1.0, "b": 0.8, "c": 0.2}
    baseline = {"a": 0.8, "b": 0.8, "c": 0.4}
    result = compare_maps(current, baseline)
    assert result["n"] == 3
    assert result["delta"] == round((0.2 + 0.0 - 0.2) / 3, 5)
    assert result["ci95"] is not None
