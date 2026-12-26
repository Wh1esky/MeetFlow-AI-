"""Normalisation, validation and application of Assistant proposals (P2)."""
import hashlib
import json
from datetime import date

from flask import current_app

from app.extensions import db
from app.action_center import (
    ProjectMeeting, ProjectTask, ensure_meeting_project,
)
from app.models import Meeting
from app.scheduling import (
    parse_holidays, parse_working_days, save_schedule_version, schedule_project,
)
from app.assistant.models import KnowledgeChunk, ProjectFile

KIND_LABELS = {
    "new_task": "New task",
    "task_update": "Update task",
    "meeting_link": "Link meeting",
    "memory_write": "Memory update",
}
TASK_STATUSES = {"pending", "in_progress", "completed", "cancelled"}
TASK_CHANGE_FIELDS = ("title", "owner", "status", "deadline_date", "duration_days")


def _text(value, limit: int) -> str:
    return " ".join(str(value or "").split())[:limit]


def _as_int(value):
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _parse_date(value):
    text = str(value or "").strip()
    if not text:
        return None
    return date.fromisoformat(text)


def _parse_duration(value):
    if value is None or value == "":
        return None
    duration = int(value)
    if duration <= 0:
        raise ValueError("Duration must be at least 1 working day.")
    return duration


def proposal_fingerprint(kind: str, payload: dict) -> str:
    """Stable fingerprint for payload-level proposal idempotency."""
    canonical = json.dumps(
        payload or {}, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), default=str,
    )
    return hashlib.sha256(f"{kind}\0{canonical}".encode("utf-8")).hexdigest()


def _citation_numbers(value, sources_by_index: dict) -> list[int]:
    raw = value if isinstance(value, list) else []
    numbers = []
    for item in raw:
        number = _as_int(item)
        if number is not None and number in sources_by_index and number not in numbers:
            numbers.append(number)
    return numbers


def normalise_proposals(raw_proposals, project, sources: list[dict]) -> list[dict]:
    """Validate model proposal drafts and keep only supported, safe fields."""
    if not isinstance(raw_proposals, list):
        return []
    by_index = {source.get("index"): source for source in sources if source.get("index")}
    normalised: list[dict] = []
    seen: set[str] = set()
    for item in raw_proposals[:5]:
        if not isinstance(item, dict):
            continue
        kind = item.get("kind")
        if kind not in KIND_LABELS:
            continue
        citations = _citation_numbers(
            item.get("citation_numbers", item.get("citations")), by_index,
        )
        payload = None
        try:
            if kind == "new_task":
                title = _text(item.get("title"), 240)
                if not title:
                    continue
                payload = {"title": title}
                owner = _text(item.get("owner"), 120)
                if owner:
                    payload["owner"] = owner
                duration = _parse_duration(item.get("duration_days"))
                if duration is not None:
                    payload["duration_days"] = duration
                deadline = _parse_date(item.get("deadline_date"))
                if deadline is not None:
                    payload["deadline_date"] = deadline.isoformat()
            elif kind == "task_update":
                task_id = _as_int(item.get("task_id"))
                task = (
                    ProjectTask.query.filter_by(id=task_id, project_id=project.id).first()
                    if task_id else None
                )
                if task is None:
                    continue
                raw_changes = item.get("changes")
                if not isinstance(raw_changes, dict):
                    continue
                changes = {}
                for field in TASK_CHANGE_FIELDS:
                    if field not in raw_changes:
                        continue
                    value = raw_changes[field]
                    if field == "title":
                        title = _text(value, 240)
                        if not title:
                            raise ValueError("Task title is required.")
                        changes[field] = title
                    elif field == "owner":
                        owner = _text(value, 120)
                        changes[field] = owner or None
                    elif field == "status":
                        if value not in TASK_STATUSES:
                            raise ValueError("Choose a valid task status.")
                        changes[field] = value
                    elif field == "deadline_date":
                        deadline = _parse_date(value)
                        changes[field] = deadline.isoformat() if deadline else None
                    elif field == "duration_days":
                        changes[field] = _parse_duration(value)
                if not changes:
                    continue
                payload = {
                    "task_id": task.id,
                    "task_title": task.title,
                    "changes": changes,
                }
            elif kind == "meeting_link":
                meeting_id = _as_int(item.get("meeting_id"))
                meeting = db.session.get(Meeting, meeting_id) if meeting_id else None
                if meeting is None:
                    continue
                payload = {"meeting_id": meeting.id, "meeting_title": meeting.title}
            elif kind == "memory_write":
                content = _text(item.get("content"), 1000)
                if not content:
                    continue
                payload = {"content": content}
        except (TypeError, ValueError):
            continue
        if payload is None:
            continue
        fingerprint = kind + json.dumps(payload, sort_keys=True, ensure_ascii=False)
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        normalised.append({
            "kind": kind,
            "payload": payload,
            "citations": citations,
            "sources": [by_index[number] for number in citations],
        })
    return normalised


def proposal_sources_valid(proposal, project) -> bool:
    """A proposal is stale when a cited chunk, file, meeting or task disappeared."""
    for source in proposal.data_sources:
        target = source.get("target") if isinstance(source, dict) else None
        if not isinstance(target, dict):
            return False
        target_type = target.get("type")
        if target_type == "chunk":
            chunk_id = _as_int(target.get("chunk_id"))
            chunk = db.session.get(KnowledgeChunk, chunk_id) if chunk_id else None
            if chunk is None or chunk.project_id != project.id:
                return False
            if target.get("source_type") == "file":
                file_id = _as_int(target.get("file_id"))
                if file_id is None or db.session.get(ProjectFile, file_id) is None:
                    return False
            elif target.get("meeting_id"):
                meeting_id = _as_int(target.get("meeting_id"))
                if (
                    meeting_id is None
                    or db.session.get(Meeting, meeting_id) is None
                    or ProjectMeeting.query.filter_by(
                        project_id=project.id, meeting_id=meeting_id,
                    ).first() is None
                ):
                    return False
        elif target_type == "task":
            task_id = _as_int(target.get("task_id"))
            task = db.session.get(ProjectTask, task_id) if task_id else None
            if task is None or task.project_id != project.id:
                return False
        elif target_type == "meeting":
            meeting_id = _as_int(target.get("meeting_id"))
            meeting = db.session.get(Meeting, meeting_id) if meeting_id else None
            if meeting is None:
                return False
            linked_here = ProjectMeeting.query.filter_by(
                project_id=project.id, meeting_id=meeting_id,
            ).first()
            if linked_here is None:
                # A pending meeting_link proposal cites an unlinked meeting as
                # its target evidence. It stays valid only while that meeting
                # still belongs to the project owner and is not linked elsewhere.
                if not (
                    proposal.kind == "meeting_link"
                    and meeting.user_id == project.user_id
                    and ProjectMeeting.query.filter_by(
                        meeting_id=meeting_id,
                    ).first() is None
                ):
                    return False
        elif target_type == "project":
            if _as_int(target.get("project_id")) != project.id:
                return False
        else:
            return False
    return True


def _evidence_from_sources(proposal) -> str:
    rows = []
    for source in proposal.data_sources:
        excerpt = (source.get("excerpt") or "").strip()
        if not excerpt:
            continue
        title = source.get("title") or "Project source"
        rows.append(f"[{title}] {excerpt}")
    return "\n\n".join(rows)[:2000]


def _recalculate(project, user_id: int) -> list[str]:
    workdays = parse_working_days(project.working_days)
    holidays, _ = parse_holidays(project.non_working_dates or "")
    project_start = project.start_date or date.today()
    project.start_date = project_start
    warnings = schedule_project(project, project_start, workdays, holidays)
    save_schedule_version(project, user_id, warnings, workdays, holidays)
    return warnings


def apply_proposal(project, proposal, user_id: int, recalculate: bool = False) -> tuple[str, str]:
    """Apply an accepted proposal. The caller commits and marks the proposal."""
    payload = proposal.payload
    if proposal.kind == "new_task":
        title = _text(payload.get("title"), 240)
        if not title:
            raise ValueError("The proposal has no task title.")
        normalised = " ".join(title.split()).casefold()
        if any(" ".join(task.title.split()).casefold() == normalised for task in project.tasks):
            raise ValueError("A task with that title already exists in this project.")
        owner = _text(payload.get("owner"), 120) or None
        deadline = _parse_date(payload.get("deadline_date"))
        duration = _parse_duration(payload.get("duration_days"))
        task = ProjectTask(
            project_id=project.id,
            title=title,
            owner=owner,
            deadline_date=deadline,
            duration_days=duration,
            evidence=_evidence_from_sources(proposal),
            confirmed=True,
        )
        project.tasks.append(task)
        db.session.flush()
        if recalculate:
            _recalculate(project, user_id)
        return f'Task "{title}" created from the proposal.', f"task:{task.id}"

    if proposal.kind == "task_update":
        task_id = _as_int(payload.get("task_id"))
        task = ProjectTask.query.filter_by(id=task_id, project_id=project.id).first()
        if task is None:
            raise ValueError("The target task no longer exists in this project.")
        raw_changes = payload.get("changes") if isinstance(payload.get("changes"), dict) else {}
        if not raw_changes:
            raise ValueError("The proposal has no task changes.")
        for field in TASK_CHANGE_FIELDS:
            if field not in raw_changes:
                continue
            value = raw_changes[field]
            if field == "title":
                title = _text(value, 240)
                if not title:
                    raise ValueError("Task title is required.")
                task.title = title
            elif field == "owner":
                task.owner = _text(value, 120) or None
            elif field == "status":
                if value not in TASK_STATUSES:
                    raise ValueError("Choose a valid task status.")
                task.status = value
            elif field == "deadline_date":
                task.deadline_date = _parse_date(value)
            elif field == "duration_days":
                task.duration_days = _parse_duration(value)
        if recalculate:
            _recalculate(project, user_id)
        return f'Task "{task.title}" updated from the proposal.', f"task:{task.id}"

    if proposal.kind == "meeting_link":
        meeting_id = _as_int(payload.get("meeting_id"))
        meeting = db.session.get(Meeting, meeting_id) if meeting_id else None
        if meeting is None:
            raise ValueError("The target meeting no longer exists.")
        ensure_meeting_project(project, meeting, user_id)
        db.session.flush()
        return f'Meeting "{meeting.title}" linked to the project.', f"meeting:{meeting.id}"

    if proposal.kind == "memory_write":
        content = _text(payload.get("content"), 1000)
        if not content:
            raise ValueError("The memory proposal has no content.")
        from app.assistant.agent.memory import append_memory_fact

        owner_id = proposal.conversation.user_id if proposal.conversation is not None else user_id
        path = append_memory_fact(
            current_app.config["DATA_DIR"], owner_id, project.id, content,
        )
        return "Memory saved for this project.", f"memory:{path}"

    raise ValueError("Unsupported proposal kind.")
