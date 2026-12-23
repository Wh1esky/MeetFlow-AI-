from app.assistant.agent.router import route_tool_names
from app.assistant.agent.runtime import _answer_citation_indexes
from app.assistant.agent.instructions import build_instructions
from app.assistant.agent.intent_schema import classify_intent
from app.assistant.agent.policy import build_tool_policy
from app.assistant.agent.skills import skill_for_intent
from app.assistant.agent.deps import ProjectAgentDeps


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


def test_agent_instructions_include_selected_skill_boundary():
    instructions = build_instructions(
        type("Project", (), {"name": "Atlas", "id": 1})(),
        skill_name="task_proposal",
        requires_approval=True,
    )

    assert "Active skill: task_proposal" in instructions
    assert "User approval is required" in instructions


def test_intent_classification_produces_a_project_status_skill_and_policy():
    intent = classify_intent("Give me a status overview of the Atlas Migration project.")

    assert intent.domain == "project"
    assert intent.action == "summarize"
    assert intent.risk_level == "low"
    assert intent.needs_approval is False
    assert skill_for_intent(intent).name == "project_status"
    assert build_tool_policy(intent).allowed_tools == ("get_project_summary",)


def test_proposal_intent_requires_approval_and_exposes_only_task_tools():
    intent = classify_intent("Create a task to publish the support runbook.")
    policy = build_tool_policy(intent)

    assert intent.action == "propose"
    assert intent.needs_approval is True
    assert "propose_new_task" in policy.allowed_tools
    assert "delete_task" in policy.forbidden_tools
    assert policy.max_tool_calls <= 4


def test_agent_dependencies_can_carry_intent_skill_and_policy_context():
    intent = classify_intent("When is the project start date?")
    policy = build_tool_policy(intent)
    deps = ProjectAgentDeps(
        user_id=1,
        project_id=2,
        conversation_id=3,
        request_id="test",
        intent=intent,
        skill_name=skill_for_intent(intent).name,
        tool_policy=policy,
    )

    assert deps.intent.action == "answer"
    assert deps.skill_name == "knowledge_answer"
    assert deps.tool_policy.max_tool_calls == 2
