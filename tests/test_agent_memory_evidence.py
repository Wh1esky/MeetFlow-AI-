from app.assistant.agent.evidence import prune_answer_citations, verify_claim_citations
from app.assistant.agent.intent_schema import classify_intent
from app.assistant.agent.memory import memory_read_needed, memory_requested
from app.assistant.agent.memory_layers import WorkingMemory


def test_memory_tools_are_only_enabled_for_explicit_memory_requests():
    assert memory_requested("Please remember that I prefer weekly updates.")
    assert memory_requested("请忘记这个偏好。")
    assert not memory_requested("What is the current project status?")


def test_new_remember_request_does_not_need_memory_read_tools():
    assert not memory_read_needed(
        "Please remember that the steering committee meets every second Thursday at 10am."
    )
    assert not memory_read_needed("记住：这个项目采用两周迭代。")
    assert memory_read_needed("What do you remember about the sprint length?")
    assert memory_read_needed("Please update the existing memory entry about the sponsor.")
    assert memory_read_needed("请忘记之前的偏好。")


def test_working_memory_is_run_scoped_and_contains_no_persistent_content():
    intent = classify_intent("When is the project start date?")
    memory = WorkingMemory.from_intent(intent, skill_name="knowledge_answer")

    assert memory.skill_name == "knowledge_answer"
    assert memory.intent.action == "answer"
    assert memory.persistent is False
    assert memory.evidence_refs == []


def test_claim_with_direct_citation_is_supported():
    checks = verify_claim_citations(
        "The project start date is 2026-02-02 [1].",
        [1],
        [{"index": 1, "title": "Project charter", "excerpt": "Start date: 2026-02-02"}],
    )

    assert checks[0].status == "supported"
    assert checks[0].citations == [1]
    assert checks[0].support_score > 0.0


def test_claim_without_citation_is_flagged():
    checks = verify_claim_citations(
        "The project is ready to launch.",
        [],
        [],
    )

    assert checks[0].status == "missing_citation"


def test_claim_with_unrelated_citation_is_unsupported():
    checks = verify_claim_citations(
        "The project start date is 2026-02-02 [1].",
        [1],
        [{"index": 1, "title": "Budget", "excerpt": "Training budget: 36000"}],
    )

    assert checks[0].status == "unsupported"


def test_prune_answer_citations_removes_unrelated_marker_but_keeps_supported_one():
    answer, citations = prune_answer_citations(
        "The project start date is 2026-02-02 [1] [2].",
        [1, 2],
        [
            {"index": 1, "title": "Project charter", "excerpt": "Start date: 2026-02-02"},
            {"index": 2, "title": "Budget", "excerpt": "Training budget: 36000"},
        ],
    )

    assert answer == "The project start date is 2026-02-02 [1]."
    assert citations == [1]
