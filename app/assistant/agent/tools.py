"""PydanticAI tool wrappers around the existing project tool implementations."""

from __future__ import annotations

from datetime import date
from typing import Any

from pydantic_ai import RunContext

from app.extensions import db
from app.models import Meeting, User
from app.action_center import ActionCandidate, Project, ProjectMeeting, ProjectTask
from app.change_center import ChangeSet
from app.assistant.agent.deps import ProjectAgentDeps
from app.assistant.agent.retry import ToolCallFailed, call_with_retry
from app.assistant.cancellation import ensure_not_cancelled
from app.assistant.models import ProjectFile
from app.assistant.retrieval import search_chunks
from app.assistant.text_extract import format_locator
from app.assistant.tools import (
    _meeting_source, _task_source, _chunk_source, _excerpt, _task_dict,
    execute_tool,
)

def _evidence_search_guard(ctx: RunContext[ProjectAgentDeps]) -> dict | None:
    """Bound evidence searches per turn; proposals get the strictest cap."""
    limit = ctx.deps.evidence_search_limit
    if limit is None:
        limit = 1 if ctx.deps.skill_name in {
            "task_proposal", "meeting_proposal",
        } else 2
    count = ctx.deps.tool_call_counts.get("evidence_search", 0) + 1
    ctx.deps.tool_call_counts["evidence_search"] = count
    if count > limit:
        amount = "one" if limit == 1 else str(limit)
        noun = "search" if limit == 1 else "searches"
        return {
            "ok": False,
            "policy_stop": True,
            "error": (
                f"Only {amount} evidence {noun} is allowed for this request. "
                "Use the evidence already returned, answer from it, or ask a "
                "focused clarification instead of searching again."
            ),
        }
    return None


def _load_project(ctx: RunContext[ProjectAgentDeps]) -> tuple[Project | None, str | None]:
    ensure_not_cancelled(ctx.deps.request_id)
    project = db.session.get(Project, ctx.deps.project_id)
    if project is None:
        return None, "Project not found."
    user = db.session.get(User, ctx.deps.user_id)
    if user is None or (not user.is_admin and project.user_id != user.id):
        return None, "You do not have access to this project."
    return project, None


def _run_existing(ctx: RunContext[ProjectAgentDeps], name: str, arguments: dict[str, Any]) -> dict:
    project, error = _load_project(ctx)
    if error:
        return {"ok": False, "error": error}
    try:
        result, _attempts = call_with_retry(
            lambda: execute_tool(name, arguments, project),
            max_attempts=2,
        )
    except ToolCallFailed as exc:
        return {"ok": False, "error": str(exc)}
    return _attach_sources(ctx, result)


def _attach_sources(ctx: RunContext[ProjectAgentDeps], result: dict) -> dict:
    if not result.get("ok"):
        return {"ok": False, "error": result.get("error") or "Tool failed."}
    sources = []
    for source in result.get("sources", []):
        registered = ctx.deps.sources.register(source)
        if registered is not None:
            sources.append(registered)
    return {"ok": True, "data": result.get("data"), "sources": sources}


def search_project_knowledge(
    ctx: RunContext[ProjectAgentDeps],
    query: str,
    top_k: int = 5,
) -> dict:
    """Search the current project's uploaded files and linked meeting transcripts/minutes.

    Use this for questions about documents, meeting discussions, decisions and evidence.
    Results include sources with citation indexes.
    """
    blocked = _evidence_search_guard(ctx)
    if blocked:
        return blocked
    project, error = _load_project(ctx)
    if error:
        return {"ok": False, "error": error}
    try:
        result, _attempts = call_with_retry(
            lambda: execute_tool(
                "search_project_knowledge", {"query": query, "top_k": top_k}, project,
            ),
            max_attempts=2,
        )
    except ToolCallFailed as exc:
        return {"ok": False, "error": str(exc)}
    preferred = ctx.deps.preferred_meeting_source
    if result.get("ok") and preferred in {"meeting_transcript", "meeting_minutes"}:
        sources = [
            source for source in result.get("sources", [])
            if source.get("kind") == preferred
        ]
        refs = {source.get("ref") for source in sources}
        data = dict(result.get("data") or {})
        data["chunks"] = [
            chunk for chunk in data.get("chunks") or []
            if chunk.get("ref") in refs
        ]
        result = {**result, "data": data, "sources": sources}
    return _attach_sources(ctx, result)


def get_project_summary(ctx: RunContext[ProjectAgentDeps]) -> dict:
    """Get the current project's status, task counts, deadline risks and linked meetings."""
    return _run_existing(ctx, "get_project_summary", {})


def list_tasks(
    ctx: RunContext[ProjectAgentDeps],
    status: str | None = None,
    owner: str | None = None,
    limit: int = 20,
) -> dict:
    """List project tasks with owner, status, dates, deadline, duration and risk."""
    return _run_existing(
        ctx,
        "list_tasks",
        {"status": status, "owner": owner, "limit": limit},
    )


def get_task(ctx: RunContext[ProjectAgentDeps], task_id: int) -> dict:
    """Get one project task by its id, including owner, dates, status and evidence."""
    project, error = _load_project(ctx)
    if error:
        return {"ok": False, "error": error}
    task = ProjectTask.query.filter_by(id=task_id, project_id=project.id).first()
    if task is None:
        return {"ok": False, "error": "Task not found in this project."}
    return _attach_sources(
        ctx,
        {
            "ok": True,
            "data": {"task": _task_dict(task), "evidence": task.evidence},
            "sources": [_task_source(task)],
        },
    )


def get_schedule(ctx: RunContext[ProjectAgentDeps]) -> dict:
    """Get the current project's deterministic schedule, deadline risks and warnings."""
    return _run_existing(ctx, "get_schedule", {})


def dry_run_schedule(
    ctx: RunContext[ProjectAgentDeps],
    task_id: int | None = None,
    duration_days: int | None = None,
    deadline_date: date | None = None,
    project_start: date | None = None,
) -> dict:
    """Run a deterministic what-if schedule without saving it.

    Use this for questions like "what if this task slips?" or "what if the deadline moves?".
    It only simulates; schedule changes must go through the existing project UI.
    """
    arguments = {
        "task_id": task_id,
        "duration_days": duration_days,
        "deadline_date": deadline_date.isoformat() if deadline_date else None,
        "project_start": project_start.isoformat() if project_start else None,
    }
    return _run_existing(ctx, "simulate_schedule", arguments)


def list_meetings(ctx: RunContext[ProjectAgentDeps]) -> dict:
    """List meetings linked to the current project."""
    return _run_existing(ctx, "list_meetings", {})


def get_meeting(ctx: RunContext[ProjectAgentDeps], meeting_id: int) -> dict:
    """Get metadata and bounded minutes/transcript excerpts for a linked meeting."""
    project, error = _load_project(ctx)
    if error:
        return {"ok": False, "error": error}
    link = ProjectMeeting.query.filter_by(project_id=project.id, meeting_id=meeting_id).first()
    if link is None or link.meeting is None:
        return {"ok": False, "error": "Meeting not found in this project."}
    meeting = link.meeting
    return _attach_sources(
        ctx,
        {
            "ok": True,
            "data": {
                "meeting": {
                    "id": meeting.id,
                    "title": meeting.title,
                    "status": meeting.status,
                    "created_at": meeting.created_at.isoformat() if meeting.created_at else None,
                    "has_transcript": bool((meeting.transcript or "").strip()),
                    "has_minutes": bool((meeting.minutes_of_meeting or "").strip()),
                    "minutes_excerpt": _excerpt(meeting.minutes_of_meeting, limit=1200),
                    "transcript_excerpt": _excerpt(meeting.transcript, limit=1200),
                }
            },
            "sources": [_meeting_source(meeting)],
        },
    )


def get_meeting_candidate(ctx: RunContext[ProjectAgentDeps], meeting_id: int) -> dict:
    """Check whether a meeting can be proposed for linking to the current project.

    Unlike get_meeting, this also finds meetings that are not linked yet. It
    returns available=true with a meeting source only when the meeting exists,
    belongs to the project owner, and is not already linked to any project.
    Unavailable results are returned as data (not tool errors) so the assistant
    can stop and clarify instead of retrying other searches.
    """
    project, error = _load_project(ctx)
    if error:
        return {"ok": False, "error": error}
    meeting = db.session.get(Meeting, meeting_id)
    if meeting is None or meeting.user_id != project.user_id:
        return {
            "ok": True,
            "data": {"available": False, "reason": "not_found", "meeting": None},
            "sources": [],
        }
    if ProjectMeeting.query.filter_by(
        project_id=project.id, meeting_id=meeting.id,
    ).first() is not None:
        return {
            "ok": True,
            "data": {
                "available": False,
                "reason": "already_linked_to_project",
                "meeting": {"id": meeting.id, "title": meeting.title},
            },
            "sources": [],
        }
    if ProjectMeeting.query.filter_by(meeting_id=meeting.id).first() is not None:
        return {
            "ok": True,
            "data": {
                "available": False,
                "reason": "already_linked_to_other_project",
                "meeting": {"id": meeting.id, "title": meeting.title},
            },
            "sources": [],
        }
    return _attach_sources(
        ctx,
        {
            "ok": True,
            "data": {
                "available": True,
                "reason": None,
                "meeting": {
                    "id": meeting.id,
                    "title": meeting.title,
                    "status": meeting.status,
                    "created_at": meeting.created_at.isoformat() if meeting.created_at else None,
                    "has_transcript": bool((meeting.transcript or "").strip()),
                    "has_minutes": bool((meeting.minutes_of_meeting or "").strip()),
                    "minutes_excerpt": _excerpt(meeting.minutes_of_meeting, limit=1200),
                    "transcript_excerpt": _excerpt(meeting.transcript, limit=1200),
                },
            },
            "sources": [_meeting_source(meeting)],
        },
    )


def search_transcript(
    ctx: RunContext[ProjectAgentDeps],
    query: str,
    meeting_id: int | None = None,
    top_k: int = 5,
) -> dict:
    """Search linked meeting transcripts or minutes. Optionally restrict to one meeting."""
    blocked = _evidence_search_guard(ctx)
    if blocked:
        return blocked
    project, error = _load_project(ctx)
    if error:
        return {"ok": False, "error": error}
    query = (query or "").strip()
    if not query:
        return {"ok": False, "error": "A search query is required."}
    if meeting_id is not None:
        link = ProjectMeeting.query.filter_by(project_id=project.id, meeting_id=meeting_id).first()
        if link is None:
            return {"ok": False, "error": "Meeting not found in this project."}
    try:
        limit = max(1, min(int(top_k), 8))
    except (TypeError, ValueError):
        limit = 5
    candidates = search_chunks(project.id, query, limit=20)
    chunks = [
        chunk for chunk in candidates
        if chunk.source_type in {"meeting_transcript", "meeting_minutes"}
        and (meeting_id is None or chunk.meeting_id == meeting_id)
    ]
    preferred = ctx.deps.preferred_meeting_source
    if preferred in {"meeting_transcript", "meeting_minutes"}:
        # A transcript-specific question must not silently fall back to notes
        # (or vice versa); return no evidence instead of the wrong source type.
        chunks = [chunk for chunk in chunks if chunk.source_type == preferred]
    chunks = chunks[:limit]
    return _attach_sources(
        ctx,
        {
            "ok": True,
            "data": {
                "chunks": [
                    {
                        "id": chunk.id,
                        "meeting_id": chunk.meeting_id,
                        "source_type": chunk.source_type,
                        "locator": format_locator(chunk.source_type, chunk.locator),
                        "text": chunk.text,
                    }
                    for chunk in chunks
                ]
            },
            "sources": [_chunk_source(chunk) for chunk in chunks],
        },
    )


def list_project_files(ctx: RunContext[ProjectAgentDeps]) -> dict:
    """List the current project's uploaded files and their indexing status."""
    project, error = _load_project(ctx)
    if error:
        return {"ok": False, "error": error}
    files = ProjectFile.query.filter_by(project_id=project.id).order_by(ProjectFile.id.desc()).all()
    return {
        "ok": True,
        "data": {
            "files": [
                {
                    "id": item.id,
                    "filename": item.filename,
                    "mime_type": item.mime_type,
                    "status": item.status,
                    "file_size": item.file_size,
                    "indexed_at": item.indexed_at.isoformat() if item.indexed_at else None,
                }
                for item in files
            ]
        },
        "sources": [],
    }


def get_project_file(ctx: RunContext[ProjectAgentDeps], file_id: int) -> dict:
    """Get one uploaded project file's metadata and indexing status."""
    project, error = _load_project(ctx)
    if error:
        return {"ok": False, "error": error}
    item = ProjectFile.query.filter_by(id=file_id, project_id=project.id).first()
    if item is None:
        return {"ok": False, "error": "File not found in this project."}
    return {
        "ok": True,
        "data": {
            "file": {
                "id": item.id,
                "filename": item.filename,
                "mime_type": item.mime_type,
                "status": item.status,
                "error_message": item.error_message,
                "file_size": item.file_size,
                "indexed_at": item.indexed_at.isoformat() if item.indexed_at else None,
                "chunks": len(item.chunks),
            }
        },
        "sources": [],
    }


def list_change_sets(ctx: RunContext[ProjectAgentDeps]) -> dict:
    """List change sets for the current project, including their status and change counts."""
    project, error = _load_project(ctx)
    if error:
        return {"ok": False, "error": error}
    change_sets = (
        ChangeSet.query.filter_by(project_id=project.id)
        .order_by(ChangeSet.created_at.desc()).limit(20).all()
    )
    return {
        "ok": True,
        "data": {
            "change_sets": [
                {
                    "id": item.id,
                    "status": item.status,
                    "meeting_id": item.meeting_id,
                    "meeting_title": item.meeting.title if item.meeting else None,
                    "change_count": len(item.changes),
                    "created_at": item.created_at.isoformat() if item.created_at else None,
                }
                for item in change_sets
            ]
        },
        "sources": [],
    }


def list_candidates(
    ctx: RunContext[ProjectAgentDeps],
    status: str | None = None,
    limit: int = 20,
) -> dict:
    """List action-item candidates from meetings linked to the current project."""
    project, error = _load_project(ctx)
    if error:
        return {"ok": False, "error": error}
    statuses = ("pending", "needs_evidence")
    if status in statuses:
        statuses = (status,)
    try:
        limit = max(1, min(int(limit), 50))
    except (TypeError, ValueError):
        limit = 20
    rows = (
        db.session.query(ActionCandidate, Meeting)
        .join(Meeting, ActionCandidate.meeting_id == Meeting.id)
        .join(ProjectMeeting, ProjectMeeting.meeting_id == Meeting.id)
        .filter(
            ProjectMeeting.project_id == project.id,
            ActionCandidate.status.in_(statuses),
        )
        .order_by(ActionCandidate.id.desc())
        .limit(limit)
        .all()
    )
    return {
        "ok": True,
        "data": {
            "candidates": [
                {
                    "id": candidate.id,
                    "meeting_id": meeting.id,
                    "meeting_title": meeting.title,
                    "title": candidate.title,
                    "owner": candidate.owner,
                    "deadline": candidate.deadline,
                    "status": candidate.status,
                    "confidence": candidate.confidence,
                    "evidence": _excerpt(candidate.evidence),
                }
                for candidate, meeting in rows
            ]
        },
        "sources": [_meeting_source(meeting) for _, meeting in rows],
    }


READ_TOOLS = [
    search_project_knowledge,
    get_project_summary,
    list_tasks,
    get_task,
    get_schedule,
    dry_run_schedule,
    list_meetings,
    get_meeting,
    get_meeting_candidate,
    search_transcript,
    list_project_files,
    get_project_file,
    list_change_sets,
    list_candidates,
]
