from app.assistant.agent.router import route_tool_names
from app.assistant.agent.runtime import _answer_citation_indexes
from app.assistant.agent.instructions import build_instructions


def test_project_status_overview_routes_to_summary_only():
    assert route_tool_names("Give me a status overview of the Atlas Migration project.") == (
        "get_project_summary",
    )


def test_project_fact_question_routes_to_knowledge_search_only():
    assert route_tool_names("When is the project start date?") == (
        "search_project_knowledge",
    )


def test_answer_markers_are_authoritative_over_extra_declared_citations():
    assert _answer_citation_indexes(
        "The start date is 2026-02-02 [2].",
        [1, 2, 3],
    ) == [2]


def test_declared_citations_are_used_when_answer_has_no_markers():
    assert _answer_citation_indexes("The project is on track.", [2, 1, 2]) == [2, 1]


def test_agent_instructions_require_claim_level_citations():
    instructions = build_instructions(
        type("Project", (), {"name": "Atlas", "id": 1})(),
    )
    assert "Every factual sentence" in instructions
    assert "Do not cite a source merely because it was returned by a tool" in instructions
