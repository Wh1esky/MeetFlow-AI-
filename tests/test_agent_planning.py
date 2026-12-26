from app.assistant.agent.intent_schema import classify_intent
from app.assistant.agent.planning import PlanStatus, build_plan, evidence_search_limit
from app.assistant.agent.skills import skill_for_intent


def test_project_status_plan_is_one_read_only_step():
    intent = classify_intent("Give me a status overview of the project.")
    plan = build_plan(intent, skill_for_intent(intent))

    assert plan.status == PlanStatus.READY
    assert plan.requires_approval is False
    assert len(plan.steps) == 1
    assert plan.steps[0].tool == "get_project_summary"
    assert plan.max_tool_calls == 1


def test_task_proposal_pydantic_plan_is_read_only():
    intent = classify_intent("Create a task to publish the support runbook.")
    plan = build_plan(intent, skill_for_intent(intent))

    assert plan.requires_approval is True
    assert [step.tool for step in plan.steps] == ["search_project_knowledge"]
    assert "propose_new_task" not in plan.allowed_tools
    assert "propose_task_update" not in plan.allowed_tools


def test_meeting_proposal_pydantic_plan_is_read_only():
    intent = classify_intent("Please propose linking meeting 12 to this project.")
    plan = build_plan(intent, skill_for_intent(intent))

    assert [step.tool for step in plan.steps] == ["get_meeting_candidate"]
    assert "propose_meeting_link" not in plan.allowed_tools


def test_explicit_task_what_if_skips_the_schedule_read_step():
    question = "What if the task 12 takes 5 days instead of 2?"
    intent = classify_intent(question)
    plan = build_plan(intent, skill_for_intent(intent), question)

    assert [step.tool for step in plan.steps] == ["dry_run_schedule"]


def test_generic_schedule_question_still_plans_schedule_read():
    question = "Show the current schedule and deadline risks."
    intent = classify_intent(question)
    plan = build_plan(intent, skill_for_intent(intent), question)

    assert [step.tool for step in plan.steps] == ["get_schedule", "dry_run_schedule"]


def test_evidence_search_limit_is_one_for_single_fact_and_three_for_composite():
    assert evidence_search_limit("knowledge_answer", "What is the approved budget?") == 1
    assert evidence_search_limit(
        "knowledge_answer",
        "What is the approved budget and the actual spending?",
    ) == 3
    assert evidence_search_limit("task_proposal", "Create a task") == 1


def test_plan_rejects_tools_outside_skill_allowlist():
    intent = classify_intent("When is the project start date?")
    plan = build_plan(intent, skill_for_intent(intent))

    assert all(step.tool in plan.allowed_tools for step in plan.steps)
    assert "delete_task" not in plan.allowed_tools
