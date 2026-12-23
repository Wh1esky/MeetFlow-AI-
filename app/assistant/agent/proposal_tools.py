"""PydanticAI tools that create pending Assistant proposals only."""

from __future__ import annotations

import json
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel
from pydantic_ai import RunContext

from app.extensions import db
from app.models import Meeting, User
from app.action_center import Project, ProjectMeeting
from app.assistant.agent.deps import ProjectAgentDeps
from app.assistant.models import AssistantProposal
from app.assistant.proposals import normalise_proposals


class TaskChanges(BaseModel):
    """The supported fields that may be changed on an existing task."""

    title: str | None = None
    owner: str | None = None
    status: Literal["pending", "in_progress", "completed", "cancelled"] | None = None
    deadline_date: date | None = None
    duration_days: int | None = None


def _has_meeting_evidence(ctx: RunContext[ProjectAgentDeps], meeting_id: int, evidence_refs: list[str] | None) -> bool:
    """Require evidence that is about the exact meeting being linked."""
    for ref in evidence_refs or []:
        source = ctx.deps.sources.get(str(ref))
        target = (source or {}).get("target") or {}
        if target.get("meeting_id") == meeting_id:
            return True
    return False


def _load_project(ctx: RunContext[ProjectAgentDeps]) -> tuple[Project | None, str | None]:
    project = db.session.get(Project, ctx.deps.project_id)
    if project is None:
        return None, "Project not found."
    user = db.session.get(User, ctx.deps.user_id)
    if user is None or (not user.is_admin and project.user_id != user.id):
        return None, "You do not have access to this project."
    return project, None


def _citation_numbers(
    ctx: RunContext[ProjectAgentDeps],
    evidence_refs: list[str] | None,
) -> tuple[list[int], str | None]:
    numbers: list[int] = []
    for ref in evidence_refs or []:
        source = ctx.deps.sources.get(str(ref))
        if source is None:
            return [], f"Unknown evidence ref: {ref}. Use only refs returned by tools in this run."
        index = source.get("index")
        if isinstance(index, int) and index not in numbers:
            numbers.append(index)
    return numbers, None


def _store_proposal(
    ctx: RunContext[ProjectAgentDeps],
    project: Project,
    normalised: dict[str, Any],
) -> AssistantProposal:
    proposal = AssistantProposal(
        conversation_id=ctx.deps.conversation_id,
        project_id=project.id,
        meeting_id=ctx.deps.meeting_id,
        kind=normalised["kind"],
        payload_json=json.dumps(normalised["payload"], ensure_ascii=False, default=str),
        sources_json=json.dumps(normalised["sources"], ensure_ascii=False, default=str),
        status="pending",
    )
    db.session.add(proposal)
    db.session.flush()
    ctx.deps.proposal_ids.append(proposal.id)
    return proposal


def _create_from_raw(
    ctx: RunContext[ProjectAgentDeps],
    raw: dict[str, Any],
) -> dict[str, Any]:
    project, error = _load_project(ctx)
    if error:
        return {"ok": False, "error": error}
    normalised = normalise_proposals([raw], project, ctx.deps.sources.all())
    if not normalised:
        return {"ok": False, "error": "The proposal is invalid or missing required fields."}
    proposal = _store_proposal(ctx, project, normalised[0])
    return {
        "ok": True,
        "proposal_id": proposal.id,
        "kind": proposal.kind,
        "status": proposal.status,
        "summary": proposal.summary,
        "sources": proposal.data_sources,
    }


def propose_new_task(
    ctx: RunContext[ProjectAgentDeps],
    title: str,
    owner: str | None = None,
    duration_days: int | None = None,
    deadline_date: date | None = None,
    evidence_refs: list[str] | None = None,
) -> dict:
    """Create a pending proposal for a new task. Call only when the user explicitly asks to create one.

    The tool does not create a task. The user must confirm the proposal in the UI.
    Evidence refs must be source refs returned by tools in this run.
    """
    citations, error = _citation_numbers(ctx, evidence_refs)
    if error:
        return {"ok": False, "error": error}
    return _create_from_raw(
        ctx,
        {
            "kind": "new_task",
            "title": title,
            "owner": owner,
            "duration_days": duration_days,
            "deadline_date": deadline_date.isoformat() if deadline_date else None,
            "citation_numbers": citations,
        },
    )


def propose_task_update(
    ctx: RunContext[ProjectAgentDeps],
    task_id: int,
    changes: TaskChanges,
    evidence_refs: list[str] | None = None,
) -> dict:
    """Create a pending proposal to update an existing task. Call only when the user explicitly asks to change a task.

    The tool does not edit the task. The user must confirm the proposal in the UI.
    """
    citations, error = _citation_numbers(ctx, evidence_refs)
    if error:
        return {"ok": False, "error": error}
    change_data = changes.model_dump(exclude_unset=True)
    if not change_data:
        return {"ok": False, "error": "At least one task change is required."}
    return _create_from_raw(
        ctx,
        {
            "kind": "task_update",
            "task_id": task_id,
            "changes": change_data,
            "citation_numbers": citations,
        },
    )


def propose_meeting_link(
    ctx: RunContext[ProjectAgentDeps],
    meeting_id: int,
    evidence_refs: list[str] | None = None,
) -> dict:
    """Create a pending proposal to link a meeting to the current project. Call only when explicitly requested.

    The tool does not create the link. The user must confirm the proposal in the UI.
    """
    project, error = _load_project(ctx)
    if error:
        return {"ok": False, "error": error}
    meeting = db.session.get(Meeting, meeting_id)
    if meeting is None:
        return {"ok": False, "error": "Meeting not found."}
    if not evidence_refs:
        return {
            "ok": False,
            "error": "Linking a meeting requires evidence refs returned by a read tool first.",
        }
    if meeting.user_id != project.user_id:
        return {"ok": False, "error": "The meeting and project must belong to the same owner."}
    link = ProjectMeeting.query.filter_by(project_id=project.id, meeting_id=meeting.id).first()
    if link is not None:
        return {"ok": False, "error": "This meeting is already linked to this project."}
    other_link = ProjectMeeting.query.filter_by(meeting_id=meeting.id).first()
    if other_link is not None:
        return {"ok": False, "error": "This meeting already belongs to another project."}
    if not _has_meeting_evidence(ctx, meeting.id, evidence_refs):
        return {
            "ok": False,
            "error": "The proposal requires evidence that belongs to the meeting being linked.",
        }
    citations, evidence_error = _citation_numbers(ctx, evidence_refs)
    if evidence_error:
        return {"ok": False, "error": evidence_error}
    return _create_from_raw(
        ctx,
        {
            "kind": "meeting_link",
            "meeting_id": meeting.id,
            "citation_numbers": citations,
        },
    )


PROPOSAL_TOOLS = [
    propose_new_task,
    propose_task_update,
    propose_meeting_link,
]
