from app.assistant.agent.intent_schema import classify_intent
from app.assistant.agent.planning import PlanStatus, build_plan
from app.assistant.agent.skills import skill_for_intent


def test_project_status_plan_is_one_read_only_step():
    intent = classify_intent("Give me a status overview of the project.")
    plan = build_plan(intent, skill_for_intent(intent))

    assert plan.status == PlanStatus.READY
    assert plan.requires_approval is False
    assert len(plan.steps) == 1
    assert plan.steps[0].tool == "get_project_summary"
    assert plan.max_tool_calls == 1


def test_task_proposal_plan_requires_evidence_and_approval():
    intent = classify_intent("Create a task to publish the support runbook.")
    plan = build_plan(intent, skill_for_intent(intent))

    assert plan.requires_approval is True
    assert [step.tool for step in plan.steps] == [
        "search_project_knowledge", "propose_new_task",
    ]
    assert plan.steps[1].depends_on == ["evidence"]


def test_plan_rejects_tools_outside_skill_allowlist():
    intent = classify_intent("When is the project start date?")
    plan = build_plan(intent, skill_for_intent(intent))

    assert all(step.tool in plan.allowed_tools for step in plan.steps)
    assert "delete_task" not in plan.allowed_tools
