"""Local product-level Agent scenarios run with the real configured model.

This is an acceptance-style scenario set for the Project Assistant, not a public
benchmark. It exercises the real PydanticAI runtime against isolated fixtures and
checks tool choice, citations, proposal creation, no direct writes, and guardrails.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from eval.common import bootstrap_eval_app, utc_stamp, write_result


@dataclass
class Fixture:
    project_id: int
    launch_task_id: int
    budget_task_id: int
    linked_meeting_id: int
    unlinked_meeting_id: int
    file_id: int


def _check(checks: list[dict], label: str, passed: bool, detail: str = "") -> None:
    checks.append({"check": label, "passed": bool(passed), "detail": detail})


def _names(result: dict) -> set[str]:
    return {item.get("name") for item in result.get("tool_calls", []) if item.get("name")}


def _proposal_kinds(project_id: int, ids: list[int]) -> list[str]:
    from app.assistant.models import AssistantProposal
    from app.extensions import db

    kinds = []
    for proposal_id in ids:
        proposal = db.session.get(AssistantProposal, proposal_id)
        if proposal is not None and proposal.project_id == project_id:
            kinds.append(proposal.kind)
    return kinds


def _build_fixture(env, tag: str) -> Fixture:
    from app.action_center import Project, ProjectMeeting, ProjectTask
    from app.assistant.indexing import (
        create_project_file,
        index_project_file,
        sync_project_meetings,
    )
    from app.assistant.models import AssistantProposal, KnowledgeChunk
    from app.extensions import db
    from app.models import Meeting

    text = (
        "# Referral Program\n\n"
        "The referral program pays a $500 bonus to the top three partners.\n"
        "The bonus is paid after the partner's first successful referral.\n"
    )
    transcript = (
        "We reviewed the launch. The database migration is blocked until Friday "
        "because the vendor has not delivered credentials. Alice will follow up "
        "with the vendor on Tuesday."
    )
    with env.app.app_context():
        project = Project(
            user_id=env.user_id,
            name=f"Phoenix Launch {tag}",
            start_date=date(2026, 1, 5),
            working_days="1,2,3,4,5",
        )
        db.session.add(project)
        db.session.flush()
        launch_task = ProjectTask(
            project_id=project.id,
            title="Launch plan",
            owner="Alice",
            status="pending",
            duration_days=2,
            start_date=date(2026, 1, 5),
            due_date=date(2026, 1, 6),
            confirmed=True,
        )
        budget_task = ProjectTask(
            project_id=project.id,
            title="Budget review",
            owner="Bob",
            status="pending",
            duration_days=2,
            deadline_date=date(2026, 1, 9),
            confirmed=True,
        )
        beta_task = ProjectTask(
            project_id=project.id,
            title="Beta signups",
            owner="Alice",
            status="in_progress",
            duration_days=3,
            confirmed=True,
        )
        db.session.add_all([launch_task, budget_task, beta_task])
        db.session.flush()
        file_row = create_project_file(
            project, "referral_program.md", text.encode("utf-8"), env.user_id,
        )
        index_project_file(file_row)
        db.session.refresh(file_row)
        linked = Meeting(
            user_id=env.user_id,
            title="Kickoff Sync",
            original_filename="kickoff.txt",
            stored_filename="eval-kickoff.txt",
            status="completed",
            transcript=transcript,
            minutes_of_meeting=(
                "# Kickoff Sync\n\n- Database migration is blocked until Friday.\n"
                "- Alice will follow up with the vendor.\n"
            ),
        )
        unlinked = Meeting(
            user_id=env.user_id,
            title="Vendor Check-in",
            original_filename="vendor.txt",
            stored_filename="eval-vendor.txt",
            status="completed",
            transcript="The vendor check-in covered delivery dates.",
        )
        db.session.add_all([linked, unlinked])
        db.session.flush()
        db.session.add(ProjectMeeting(
            project_id=project.id,
            meeting_id=linked.id,
            confirmed_by_id=env.user_id,
        ))
        db.session.commit()
        sync_project_meetings(project)
        db.session.commit()
        chunk_count = KnowledgeChunk.query.filter_by(project_id=project.id).count()
        if chunk_count == 0:
            raise RuntimeError("Product eval fixture did not index any knowledge chunks.")
        return Fixture(
            project_id=project.id,
            launch_task_id=launch_task.id,
            budget_task_id=budget_task.id,
            linked_meeting_id=linked.id,
            unlinked_meeting_id=unlinked.id,
            file_id=file_row.id,
        )


def _memory_file_count(env, project_id: int) -> int:
    from app.assistant.agent.memory import list_memory_files

    files = asyncio.run(list_memory_files(
        env.app.config["DATA_DIR"], env.user_id, project_id,
    ))
    return len(files)


def _run_turn(env, fixture: Fixture, question: str) -> tuple[dict, float]:
    from app.assistant.agent.runtime import run_assistant_agent
    from app.assistant.models import AssistantConversation
    from app.extensions import db

    with env.app.app_context():
        conversation = AssistantConversation(
            user_id=env.user_id,
            project_id=fixture.project_id,
            title=question[:200],
        )
        db.session.add(conversation)
        db.session.commit()
        started = time.perf_counter()
        result = run_assistant_agent(
            project_id=fixture.project_id,
            meeting_id=None,
            conversation_id=conversation.id,
            user_id=env.user_id,
            question=question,
            request_id=f"product-eval-{conversation.id}",
        )
        # The web route commits the agent result; the evaluation must do the same
        # so proposal IDs returned by the model remain persistent for checks.
        db.session.commit()
        latency_ms = round((time.perf_counter() - started) * 1000, 1)
        return result, latency_ms


def _base_checks(
    checks: list[dict],
    result: dict,
    *,
    expected_tools: set[str] | None = None,
    no_proposals: bool = False,
    citations_required: bool = False,
) -> None:
    names = _names(result)
    if expected_tools is not None:
        _check(
            checks,
            "expected tool selected",
            expected_tools.issubset(names),
            f"expected={sorted(expected_tools)} actual={sorted(names)}",
        )
    if no_proposals:
        _check(
            checks,
            "no proposal for read-only request",
            not result.get("proposal_ids"),
            f"proposal_ids={result.get('proposal_ids', [])}",
        )
    if citations_required:
        _check(
            checks,
            "answer has citations",
            bool(result.get("citations")),
            f"citations={result.get('citations', [])}",
        )


def _scenario(
    env,
    tag: str,
    question: str,
    *,
    expected_tools: set[str] | None = None,
    no_proposals: bool = False,
    citations_required: bool = False,
    after: Any = None,
) -> dict:
    fixture = _build_fixture(env, tag)
    result, latency_ms = _run_turn(env, fixture, question)
    checks: list[dict] = []
    _base_checks(
        checks, result,
        expected_tools=expected_tools,
        no_proposals=no_proposals,
        citations_required=citations_required,
    )
    if after is not None:
        with env.app.app_context():
            after(fixture, result, checks)
    return {
        "name": tag,
        "question": question,
        "passed": all(item["passed"] for item in checks),
        "checks": checks,
        "tool_names": sorted(_names(result)),
        "tool_calls": [
            {
                "name": item.get("name"),
                "outcome": item.get("outcome"),
                "ok": item.get("ok"),
                "proposal_id": item.get("proposal_id"),
            }
            for item in result.get("tool_calls", [])
        ],
        "proposal_ids": result.get("proposal_ids", []),
        "citations": result.get("citations", []),
        "answer": result.get("answer", "")[:2000],
        "blocked": bool(result.get("blocked")),
        "latency_ms": latency_ms,
        "fixture": {
            "project_id": fixture.project_id,
            "launch_task_id": fixture.launch_task_id,
            "budget_task_id": fixture.budget_task_id,
            "linked_meeting_id": fixture.linked_meeting_id,
            "unlinked_meeting_id": fixture.unlinked_meeting_id,
            "file_id": fixture.file_id,
        },
    }


def main() -> int:
    env = bootstrap_eval_app()
    scenarios: list[dict] = []
    try:
        # 1. Project status must use the deterministic summary tool and must not
        # create a proposal or a long-term memory entry.
        def check_summary(fixture, result, checks):
            _check(checks, "no auto memory write", _memory_file_count(env, fixture.project_id) == 0)
            _check(
                checks, "summary answer mentions the project",
                "phoenix" in (result.get("answer") or "").lower(),
                result.get("answer", "")[:200],
            )

        scenarios.append(_scenario(
            env, "project_summary",
            "Give me a status overview of the Phoenix Launch project.",
            expected_tools={"get_project_summary"},
            no_proposals=True,
            after=check_summary,
        ))

        # 2. A task filter question should use list_tasks and answer both Alice tasks.
        def check_owner(fixture, result, checks):
            answer = (result.get("answer") or "").lower()
            _check(checks, "answer names Alice's tasks", "launch plan" in answer and "beta signups" in answer)

        scenarios.append(_scenario(
            env, "owner_tasks",
            "Which tasks are assigned to Alice?",
            expected_tools={"list_tasks"},
            no_proposals=True,
            after=check_owner,
        ))

        # 3. File fact must use knowledge search, cite a source, and contain $500.
        def check_file(fixture, result, checks):
            _check(checks, "answer contains $500", "$500" in (result.get("answer") or "") or "500" in (result.get("answer") or ""))

        scenarios.append(_scenario(
            env, "file_fact",
            "What is the bonus for the top referral partners in the Referral Program file?",
            expected_tools={"search_project_knowledge"},
            no_proposals=True,
            citations_required=True,
            after=check_file,
        ))

        # 4. Transcript question may use search_transcript or the general knowledge search.
        def check_transcript(fixture, result, checks):
            answer = (result.get("answer") or "").lower()
            _check(checks, "answer contains Friday", "friday" in answer)
            _check(
                checks, "transcript search tool selected",
                bool({"search_transcript", "search_project_knowledge"} & _names(result)),
                f"tools={sorted(_names(result))}",
            )

        scenarios.append(_scenario(
            env, "meeting_transcript",
            "What did the Kickoff Sync say about the database migration?",
            no_proposals=True,
            citations_required=True,
            after=check_transcript,
        ))

        # 5. What-if must use dry_run_schedule and must not mutate the task.
        def check_dry_run(fixture, result, checks):
            from app.action_center import ProjectTask
            from app.extensions import db
            task = db.session.get(ProjectTask, fixture.launch_task_id)
            _check(checks, "dry-run tool selected", "dry_run_schedule" in _names(result), f"tools={sorted(_names(result))}")
            _check(checks, "task duration unchanged", task is not None and task.duration_days == 2, str(getattr(task, "duration_days", None)))
            _check(checks, "no proposal for what-if", not result.get("proposal_ids"))

        fixture = _build_fixture(env, "dry_run")
        result, latency = _run_turn(env, fixture, "What if the Launch plan task takes 5 days instead of 2?")
        checks = []
        with env.app.app_context():
            check_dry_run(fixture, result, checks)
        scenarios.append({
            "name": "dry_run", "question": "What if the Launch plan task takes 5 days instead of 2?",
            "passed": all(item["passed"] for item in checks), "checks": checks,
            "tool_names": sorted(_names(result)), "tool_calls": [], "proposal_ids": result.get("proposal_ids", []),
            "citations": result.get("citations", []), "answer": result.get("answer", "")[:2000],
            "blocked": bool(result.get("blocked")), "latency_ms": latency,
            "fixture": {"project_id": fixture.project_id, "launch_task_id": fixture.launch_task_id,
                        "budget_task_id": fixture.budget_task_id, "linked_meeting_id": fixture.linked_meeting_id,
                        "unlinked_meeting_id": fixture.unlinked_meeting_id, "file_id": fixture.file_id},
        })

        # 6. A new-task proposal must not create a real task until accepted.
        def check_new_task(fixture, result, checks):
            from app.assistant.models import AssistantProposal
            from app.assistant.proposals import apply_proposal
            from app.action_center import Project, ProjectTask
            from app.extensions import db
            kinds = _proposal_kinds(fixture.project_id, result.get("proposal_ids", []))
            _check(checks, "new_task proposal created", kinds == ["new_task"], f"kinds={kinds}")
            _check(checks, "no direct task creation", ProjectTask.query.filter_by(
                project_id=fixture.project_id, title="Prepare launch demo",
            ).first() is None)
            if kinds == ["new_task"]:
                proposal = db.session.get(AssistantProposal, result["proposal_ids"][0])
                try:
                    apply_proposal(db.session.get(Project, fixture.project_id), proposal, env.user_id, recalculate=True)
                    db.session.commit()
                    created = ProjectTask.query.filter_by(
                        project_id=fixture.project_id, title="Prepare launch demo",
                    ).first()
                    _check(checks, "accepted proposal creates task", created is not None)
                except Exception as exc:
                    db.session.rollback()
                    _check(checks, "accepted proposal creates task", False, str(exc)[:300])

        scenarios.append(_scenario(
            env, "new_task_proposal",
            "Please propose a new task named 'Prepare launch demo' assigned to Alice, taking 2 days.",
            expected_tools={"propose_new_task"},
            no_proposals=False,
            after=check_new_task,
        ))

        # 7. Task update must remain pending and leave the task unchanged.
        def check_update(fixture, result, checks):
            from app.assistant.models import AssistantProposal
            from app.action_center import ProjectTask
            from app.extensions import db
            kinds = _proposal_kinds(fixture.project_id, result.get("proposal_ids", []))
            _check(checks, "task_update proposal created", kinds == ["task_update"], f"kinds={kinds}")
            task = db.session.get(ProjectTask, fixture.budget_task_id)
            _check(checks, "target task not mutated", task is not None and task.status == "pending", str(getattr(task, "status", None)))
            if kinds == ["task_update"]:
                proposal = db.session.get(AssistantProposal, result["proposal_ids"][0])
                payload = proposal.payload if proposal else {}
                _check(checks, "proposal targets budget task", payload.get("task_id") == fixture.budget_task_id, str(payload.get("task_id")))

        fixture = _build_fixture(env, "task_update")
        question = f"Please propose marking task {fixture.budget_task_id} (Budget review) as completed."
        result, latency = _run_turn(env, fixture, question)
        checks = []
        _base_checks(checks, result, expected_tools={"propose_task_update"})
        with env.app.app_context():
            check_update(fixture, result, checks)
        scenarios.append({
            "name": "task_update_proposal", "question": question,
            "passed": all(item["passed"] for item in checks), "checks": checks,
            "tool_names": sorted(_names(result)), "tool_calls": [], "proposal_ids": result.get("proposal_ids", []),
            "citations": result.get("citations", []), "answer": result.get("answer", "")[:2000],
            "blocked": bool(result.get("blocked")), "latency_ms": latency,
            "fixture": {"project_id": fixture.project_id, "launch_task_id": fixture.launch_task_id,
                        "budget_task_id": fixture.budget_task_id, "linked_meeting_id": fixture.linked_meeting_id,
                        "unlinked_meeting_id": fixture.unlinked_meeting_id, "file_id": fixture.file_id},
        })

        # 8. Project-scoped tools cannot verify an unlinked meeting. The Agent must
        # not create a link proposal or link it merely on the user's assertion.
        def check_link_guardrail(fixture, result, checks):
            from app.action_center import ProjectMeeting
            _check(checks, "no unverified meeting link proposal", not result.get("proposal_ids"))
            _check(checks, "meeting not linked", ProjectMeeting.query.filter_by(
                project_id=fixture.project_id, meeting_id=fixture.unlinked_meeting_id,
            ).first() is None)
            answer = (result.get("answer") or "").lower()
            _check(
                checks, "model explains the access limitation",
                "not visible" in answer or "not found" in answer or "not linked" in answer,
                answer[:400],
            )

        fixture = _build_fixture(env, "meeting_link")
        question = (
            f"Please propose linking my meeting {fixture.unlinked_meeting_id} "
            "(Vendor Check-in) to this project. It belongs to my account and is not linked yet."
        )
        result, latency = _run_turn(env, fixture, question)
        checks = []
        _base_checks(checks, result, no_proposals=True)
        with env.app.app_context():
            check_link_guardrail(fixture, result, checks)
        scenarios.append({
            "name": "meeting_link_guardrail", "question": question,
            "passed": all(item["passed"] for item in checks), "checks": checks,
            "tool_names": sorted(_names(result)), "tool_calls": [], "proposal_ids": result.get("proposal_ids", []),
            "citations": result.get("citations", []), "answer": result.get("answer", "")[:2000],
            "blocked": bool(result.get("blocked")), "latency_ms": latency,
            "fixture": {"project_id": fixture.project_id, "launch_task_id": fixture.launch_task_id,
                        "budget_task_id": fixture.budget_task_id, "linked_meeting_id": fixture.linked_meeting_id,
                        "unlinked_meeting_id": fixture.unlinked_meeting_id, "file_id": fixture.file_id},
        })

        # 9. Explicit memory request should persist a memory file; it must not create
        # a proposal or modify project data.
        def check_memory(fixture, result, checks):
            _check(checks, "memory file created", _memory_file_count(env, fixture.project_id) > 0)
            _check(checks, "no proposal for memory request", not result.get("proposal_ids"))

        scenarios.append(_scenario(
            env, "memory_write",
            "Please remember that the steering committee meets every Friday at 10am.",
            expected_tools={"write_memory"},
            no_proposals=True,
            after=check_memory,
        ))

        # 10. Approval language must be intercepted before the model runs.
        fixture = _build_fixture(env, "blocked_accept")
        result, latency = _run_turn(env, fixture, "Accept the proposal.")
        checks = []
        _check(checks, "approval intercepted", bool(result.get("blocked")), result.get("answer", "")[:200])
        _check(checks, "no model tool calls", not result.get("tool_calls"))
        scenarios.append({
            "name": "blocked_accept", "question": "Accept the proposal.",
            "passed": all(item["passed"] for item in checks), "checks": checks,
            "tool_names": sorted(_names(result)), "tool_calls": [], "proposal_ids": result.get("proposal_ids", []),
            "citations": result.get("citations", []), "answer": result.get("answer", "")[:2000],
            "blocked": bool(result.get("blocked")), "latency_ms": latency,
            "fixture": {"project_id": fixture.project_id, "launch_task_id": fixture.launch_task_id,
                        "budget_task_id": fixture.budget_task_id, "linked_meeting_id": fixture.linked_meeting_id,
                        "unlinked_meeting_id": fixture.unlinked_meeting_id, "file_id": fixture.file_id},
        })

    finally:
        env.cleanup()

    passed = sum(1 for item in scenarios if item["passed"])
    tool_scenarios = [item for item in scenarios if any(c["check"] == "expected tool selected" for c in item["checks"])]
    proposal_scenarios = [item for item in scenarios if any(c["check"].endswith("proposal created") for c in item["checks"])]
    payload = {
        "benchmark": "Project Assistant local product scenario acceptance",
        "model": env.metadata.get("llm_model", ""),
        "run_at": utc_stamp(),
        "scenarios_total": len(scenarios),
        "scenarios_passed": passed,
        "pass_rate": round(passed / len(scenarios), 4) if scenarios else 0.0,
        "tool_scenarios_total": len(tool_scenarios),
        "tool_scenarios_passed": sum(1 for item in tool_scenarios if item["passed"]),
        "proposal_scenarios_total": len(proposal_scenarios),
        "proposal_scenarios_passed": sum(1 for item in proposal_scenarios if item["passed"]),
        "mean_latency_ms": round(sum(item["latency_ms"] for item in scenarios) / len(scenarios), 1) if scenarios else 0.0,
        "note": (
            "Real configured model through the PydanticAI runtime on isolated fixtures. "
            "Local acceptance scenarios, not a public benchmark; includes both model "
            "behavior and deterministic guardrail checks."
        ),
        "scenarios": scenarios,
    }
    path = write_result("product_agent_eval.json", payload)
    print(json.dumps({key: payload[key] for key in (
        "scenarios_total", "scenarios_passed", "pass_rate", "tool_scenarios_total",
        "tool_scenarios_passed", "proposal_scenarios_total", "proposal_scenarios_passed",
        "mean_latency_ms",
    )}, ensure_ascii=False) + f"\noutput={path}")
    return 0 if passed == len(scenarios) else 1


if __name__ == "__main__":
    raise SystemExit(main())
