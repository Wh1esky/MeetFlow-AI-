from app.assistant.agent.runtime import _answer_citation_indexes
from app.assistant.agent.instructions import build_instructions
from app.assistant.agent.intent_schema import classify_intent
from app.assistant.agent.policy import build_tool_policy
from app.assistant.agent.skills import skill_for_intent
from app.assistant.agent.deps import ProjectAgentDeps
from app.assistant.agent.planning import PlanStep


def test_project_status_overview_routes_to_summary_only():
    intent = classify_intent("Give me a status overview of the Atlas Migration project.")
    assert build_tool_policy(intent).allowed_tools == (
        "get_project_summary",
    )


def test_project_fact_question_routes_to_knowledge_search_only():
    intent = classify_intent("When is the project start date?")
    assert build_tool_policy(intent).allowed_tools == (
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
        skill_name="knowledge_answer",
    )

    assert "Active skill: knowledge_answer" in instructions
    assert "This runtime is read-only" in instructions


def test_proposal_instructions_do_not_expose_pydanticai_write_tools():
    plan = type("Plan", (), {"steps": [
        PlanStep(
            step_id="evidence", goal="evidence", tool="search_project_knowledge",
            optional=True,
        ),
    ]})()
    instructions = build_instructions(
        type("Project", (), {"name": "Atlas", "id": 1})(),
        skill_name="task_proposal",
        plan=plan,
    )

    assert "evidence:search_project_knowledge (optional)" in instructions
    assert "propose_new_task" not in instructions
    assert "propose_*" not in instructions
    assert "separate proposal workflow" in instructions


def test_meeting_proposal_instructions_are_graph_owned():
    instructions = build_instructions(
        type("Project", (), {"name": "Atlas", "id": 1})(),
        skill_name="meeting_proposal",
    )

    assert "propose_meeting_link" not in instructions
    assert "separate proposal workflow" in instructions


def test_transcript_instructions_require_transcript_source_citation():
    instructions = build_instructions(
        type("Project", (), {"name": "Atlas", "id": 1})(),
        skill_name="meeting_answer",
        question="What did the transcript say about the start date?",
    )

    assert "Use `search_transcript`" in instructions


def test_intent_classification_produces_a_project_status_skill_and_policy():
    intent = classify_intent("Give me a status overview of the Atlas Migration project.")

    assert intent.domain == "project"
    assert intent.action == "summarize"
    assert intent.risk_level == "low"
    assert intent.needs_approval is False
    assert skill_for_intent(intent).name == "project_status"
    assert build_tool_policy(intent).allowed_tools == ("get_project_summary",)


def test_task_queries_expose_task_tools_even_when_question_uses_how_many():
    intent = classify_intent("How many tasks are in progress?")

    assert intent.domain == "task"
    assert intent.action == "answer"
    assert "list_tasks" in build_tool_policy(intent).allowed_tools


def test_meeting_detail_queries_expose_meeting_tools():
    intent = classify_intent("Show me the details of meeting 12.")

    assert intent.domain == "meeting"
    assert "get_meeting" in build_tool_policy(intent).allowed_tools


def test_transcript_follow_up_routes_to_transcript_search():
    intent = classify_intent("What did the Kickoff Sync transcript say about the start date?")

    assert intent.domain == "meeting"
    assert intent.required_tools == ["search_transcript"]


def test_schedule_what_if_queries_expose_simulation_tools():
    intent = classify_intent("What if the task 12 takes 5 days instead of 2?")

    assert intent.domain == "schedule"
    assert intent.action == "simulate"
    assert "dry_run_schedule" in build_tool_policy(intent).allowed_tools


def test_documentation_question_about_committee_schedule_is_knowledge():
    question = (
        "What does the project documentation say about the steering "
        "committee schedule?"
    )
    intent = classify_intent(question)

    assert intent.domain == "knowledge"
    assert build_tool_policy(intent).allowed_tools == ("search_project_knowledge",)


def test_explicit_task_what_if_exposes_only_direct_dry_run():
    question = "What if the task 12 takes 5 days instead of 2?"
    intent = classify_intent(question)

    assert build_tool_policy(intent, question).allowed_tools == ("dry_run_schedule",)


def test_meeting_list_question_is_not_a_write_proposal():
    intent = classify_intent("Which meetings are linked to this project?")

    assert intent.domain == "meeting"
    assert intent.action == "answer"
    assert "list_meetings" in build_tool_policy(intent).allowed_tools
    assert "propose_meeting_link" not in build_tool_policy(intent).allowed_tools


def test_meeting_link_proposal_exposes_candidate_lookup():
    intent = classify_intent("Please propose linking meeting 12 to this project.")
    policy = build_tool_policy(intent)

    assert "get_meeting_candidate" in policy.allowed_tools
    assert "propose_meeting_link" not in policy.allowed_tools


def test_change_sets_and_candidates_route_to_their_list_tools():
    change_intent = classify_intent("List change sets for this project.")
    candidate_intent = classify_intent(
        "Show action-item candidates from linked meetings."
    )

    assert build_tool_policy(change_intent).allowed_tools == ("list_change_sets",)
    assert build_tool_policy(candidate_intent).allowed_tools == ("list_candidates",)


def test_task_and_linked_meeting_count_routes_to_project_summary():
    intent = classify_intent(
        "How many tasks and linked meetings does the project have?"
    )

    assert build_tool_policy(intent).allowed_tools == ("get_project_summary",)


def test_file_status_queries_expose_file_tools():
    intent = classify_intent("What is the indexing status of file 3?")

    assert "get_project_file" in build_tool_policy(intent).allowed_tools


def test_explicit_memory_request_uses_memory_skill():
    intent = classify_intent("Please remember that weekly updates are preferred.")

    assert intent.domain == "memory"
    assert intent.action == "remember"
    assert skill_for_intent(intent).name == "memory_management"
    assert "write_memory" in build_tool_policy(intent).allowed_tools


def test_proposal_intent_requires_approval_without_write_tools():
    intent = classify_intent("Create a task to publish the support runbook.")
    policy = build_tool_policy(intent)

    assert intent.action == "propose"
    assert intent.needs_approval is True
    assert "propose_new_task" not in policy.allowed_tools
    assert "propose_task_update" not in policy.allowed_tools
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
    assert deps.tool_policy.max_tool_calls == 4
