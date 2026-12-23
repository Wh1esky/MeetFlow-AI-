"""Implementations for the Project Assistant read-only tools."""
from datetime import date
from types import SimpleNamespace

from app.assistant.models import KnowledgeChunk
from app.assistant.retrieval import search_chunks
from app.assistant.text_extract import format_locator
from app.action_center import Project, ProjectMeeting, ProjectTask
from app.scheduling import ScheduleVersion, has_deadline_risk, schedule_project

TASK_STATUSES = ("pending", "in_progress", "completed", "cancelled")




def _iso(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, (date,)):
        return value.isoformat()
    return str(value)


def _excerpt(value, limit: int = 300) -> str:
    text = " ".join((value or "").split())
    text = text.lstrip("#").lstrip()
    return text[:limit]


def _task_dict(task: ProjectTask) -> dict:
    return {
        "id": task.id,
        "title": task.title,
        "owner": task.owner,
        "status": task.status,
        "deadline": task.deadline,
        "deadline_date": _iso(task.deadline_date),
        "start_date": _iso(task.start_date),
        "due_date": _iso(task.due_date),
        "duration_days": task.duration_days,
        "depends_on_id": task.depends_on_id,
        "meeting_id": task.meeting_id,
        "risk": has_deadline_risk(task),
    }


def _task_source(task: ProjectTask) -> dict:
    parts = []
    if task.owner:
        parts.append(f"Owner: {task.owner}")
    if task.status:
        parts.append(f"Status: {task.status}")
    if task.start_date and task.due_date:
        parts.append(f"{task.start_date.isoformat()} → {task.due_date.isoformat()}")
    if task.deadline_date:
        parts.append(f"Deadline: {task.deadline_date.isoformat()}")
    if has_deadline_risk(task):
        parts.append("Deadline risk")
    return {
        "ref": f"task:{task.id}",
        "kind": "task",
        "kind_label": "Project task",
        "title": task.title,
        "locator": " · ".join(parts) or "Project task",
        "excerpt": _excerpt(task.evidence),
        "target": {"type": "task", "task_id": task.id},
    }


def _meeting_source(meeting) -> dict:
    return {
        "ref": f"meeting:{meeting.id}",
        "kind": "meeting",
        "kind_label": "Meeting",
        "title": meeting.title,
        "locator": " · ".join(
            part for part in [
                meeting.status.capitalize() if meeting.status else None,
                _iso(meeting.created_at)[:10] if meeting.created_at else None,
            ] if part
        ),
        "excerpt": _excerpt(meeting.minutes_of_meeting or meeting.transcript),
        "target": {"type": "meeting", "meeting_id": meeting.id},
    }


def _chunk_source(chunk: KnowledgeChunk) -> dict:
    locator = format_locator(chunk.source_type, chunk.locator)
    target = {"type": "chunk", "chunk_id": chunk.id, "source_type": chunk.source_type}
    if chunk.source_type == "file" and chunk.file is not None:
        return {
            "ref": f"chunk:{chunk.id}",
            "kind": "file",
            "kind_label": "Project file",
            "title": chunk.file.filename,
            "locator": locator or f"chunk {chunk.chunk_index + 1}",
            "excerpt": _excerpt(chunk.text),
            "target": {**target, "file_id": chunk.file_id},
        }
    meeting = chunk.meeting
    return {
        "ref": f"chunk:{chunk.id}",
        "kind": "meeting_transcript" if chunk.source_type == "meeting_transcript" else "meeting_minutes",
        "kind_label": "Meeting transcript" if chunk.source_type == "meeting_transcript" else "Meeting notes",
        "title": meeting.title if meeting is not None else "Meeting",
        "locator": locator or f"chunk {chunk.chunk_index + 1}",
        "excerpt": _excerpt(chunk.text),
        "target": {**target, "meeting_id": chunk.meeting_id},
    }


def _search_project_knowledge(project: Project, arguments: dict) -> dict:
    query = str(arguments.get("query") or "").strip()
    if not query:
        return {"ok": False, "error": "A search query is required."}
    try:
        top_k = int(arguments.get("top_k") or 5)
    except (TypeError, ValueError):
        top_k = 5
    top_k = max(1, min(top_k, 8))
    chunks = search_chunks(project.id, query, limit=top_k)
    return {
        "ok": True,
        "data": {
            "query": query,
            "chunks": [
                {
                    "ref": f"chunk:{chunk.id}",
                    "source_type": chunk.source_type,
                    "text": chunk.text,
                    "locator": format_locator(chunk.source_type, chunk.locator),
                }
                for chunk in chunks
            ],
        },
        "sources": [_chunk_source(chunk) for chunk in chunks],
    }


def _get_project_summary(project: Project) -> dict:
    tasks = project.tasks
    linked = ProjectMeeting.query.filter_by(project_id=project.id).all()
    counts: dict[str, int] = {}
    for task in tasks:
        counts[task.status] = counts.get(task.status, 0) + 1
    at_risk = sum(1 for task in tasks if has_deadline_risk(task))
    latest = (
        ScheduleVersion.query
        .filter_by(project_id=project.id)
        .order_by(ScheduleVersion.created_at.desc(), ScheduleVersion.id.desc())
        .first()
    )
    warning_count = len(latest.warning_list) if latest else 0
    data = {
        "project": project.name,
        "start_date": _iso(project.start_date),
        "working_days": project.working_days,
        "task_count": len(tasks),
        "status_counts": counts,
        "at_risk_count": at_risk,
        "linked_meeting_count": len(linked),
        "latest_schedule_warning_count": warning_count,
    }
    sources = [{
        "ref": f"project:{project.id}",
        "kind": "project",
        "kind_label": "Project data",
        "title": project.name,
        "locator": "Project overview",
        "excerpt": (
            f"{len(tasks)} tasks, {at_risk} at risk, {len(linked)} linked meetings. "
            f"Latest schedule warnings: {warning_count}."
        ),
        "target": {"type": "project", "project_id": project.id},
    }]
    return {"ok": True, "data": data, "sources": sources}


def _list_tasks(project: Project, arguments: dict) -> dict:
    status = str(arguments.get("status") or "").strip()
    owner = str(arguments.get("owner") or "").strip().casefold()
    try:
        limit = int(arguments.get("limit") or 20)
    except (TypeError, ValueError):
        limit = 20
    limit = max(1, min(limit, 50))
    tasks = sorted(project.tasks, key=lambda task: (
        {"in_progress": 0, "pending": 1, "completed": 2, "cancelled": 3}.get(task.status, 9),
        task.due_date or date.max,
        task.id,
    ))
    if status in TASK_STATUSES:
        tasks = [task for task in tasks if task.status == status]
    if owner:
        tasks = [task for task in tasks if (task.owner or "").casefold().find(owner) >= 0]
    tasks = tasks[:limit]
    return {
        "ok": True,
        "data": {"tasks": [_task_dict(task) for task in tasks]},
        "sources": [_task_source(task) for task in tasks],
    }


def _get_schedule(project: Project) -> dict:
    tasks = sorted(project.tasks, key=lambda task: (
        task.start_date or date.max, task.due_date or date.max, task.id,
    ))
    latest = (
        ScheduleVersion.query
        .filter_by(project_id=project.id)
        .order_by(ScheduleVersion.created_at.desc(), ScheduleVersion.id.desc())
        .first()
    )
    data = {
        "project_start": _iso(project.start_date),
        "working_days": project.working_days,
        "latest_schedule": {
            "created_at": _iso(latest.created_at) if latest else None,
            "task_count": latest.task_count if latest else None,
            "warnings": latest.warning_list if latest else [],
        },
        "tasks": [_task_dict(task) for task in tasks],
    }
    return {"ok": True, "data": data, "sources": [_task_source(task) for task in tasks]}


def _simulate_schedule(project: Project, arguments: dict) -> dict:
    task_id = arguments.get("task_id")
    task_id = int(task_id) if task_id not in (None, "") else None
    target = None
    if task_id is not None:
        target = next((task for task in project.tasks if task.id == task_id), None)
        if target is None:
            return {"ok": False, "error": "Task not found in this project."}

    changed_fields = {}
    if arguments.get("duration_days") not in (None, ""):
        if target is None:
            return {"ok": False, "error": "Choose a task to simulate a duration change."}
        try:
            duration = int(arguments["duration_days"])
        except (TypeError, ValueError) as exc:
            raise ValueError("Duration must be a whole number of working days.") from exc
        if duration <= 0:
            raise ValueError("Duration must be at least 1 working day.")
        changed_fields["duration_days"] = duration
    if arguments.get("deadline_date") not in (None, ""):
        if target is None:
            return {"ok": False, "error": "Choose a task to simulate a deadline change."}
        try:
            changed_fields["deadline_date"] = date.fromisoformat(
                str(arguments["deadline_date"]).strip(),
            ).isoformat()
        except ValueError as exc:
            raise ValueError("Deadline date must be YYYY-MM-DD.") from exc
    project_start = None
    if arguments.get("project_start") not in (None, ""):
        try:
            project_start = date.fromisoformat(str(arguments["project_start"]).strip())
        except ValueError as exc:
            raise ValueError("Project start must be YYYY-MM-DD.") from exc
    if not changed_fields and project_start is None:
        return {"ok": False, "error": "Provide a schedule change to simulate."}

    clones = []
    for task in project.tasks:
        clone = SimpleNamespace(
            id=task.id,
            title=task.title,
            status=task.status,
            confirmed=task.confirmed,
            depends_on_id=task.depends_on_id,
            date_locked=task.date_locked,
            start_date=task.start_date,
            due_date=task.due_date,
            duration_days=task.duration_days,
            deadline_date=task.deadline_date,
        )
        if target is not None and task.id == target.id:
            if "duration_days" in changed_fields:
                clone.duration_days = changed_fields["duration_days"]
            if "deadline_date" in changed_fields:
                clone.deadline_date = date.fromisoformat(changed_fields["deadline_date"])
        clones.append(clone)

    project_clone = SimpleNamespace(
        id=project.id,
        start_date=project_start or project.start_date,
        working_days=project.working_days,
        non_working_dates=project.non_working_dates,
        tasks=clones,
    )
    warnings = schedule_project(project_clone)
    original_by_id = {task.id: task for task in project.tasks}
    tasks_data = []
    changed_tasks = []
    for clone in clones:
        original = original_by_id.get(clone.id)
        item = {
            "id": clone.id,
            "title": clone.title,
            "start_date": _iso(clone.start_date),
            "due_date": _iso(clone.due_date),
            "duration_days": clone.duration_days,
            "deadline_date": _iso(clone.deadline_date),
            "risk": has_deadline_risk(clone),
        }
        tasks_data.append(item)
        if original is not None and (
            clone.start_date != original.start_date or clone.due_date != original.due_date
        ):
            changed_tasks.append({
                "id": clone.id,
                "title": clone.title,
                "before": {
                    "start_date": _iso(original.start_date),
                    "due_date": _iso(original.due_date),
                },
                "after": {
                    "start_date": _iso(clone.start_date),
                    "due_date": _iso(clone.due_date),
                },
            })
    return {
        "ok": True,
        "data": {
            "note": "Simulation only. No dates were saved.",
            "changes": {
                **changed_fields,
                **({"project_start": project_start.isoformat()} if project_start else {}),
            },
            "warnings": warnings,
            "tasks": tasks_data,
            "changed_tasks": changed_tasks,
        },
        "sources": [
            _task_source(original_by_id[item["id"]])
            for item in changed_tasks
            if item["id"] in original_by_id
        ],
    }


def _list_meetings(project: Project) -> dict:
    links = ProjectMeeting.query.filter_by(project_id=project.id).all()
    meetings = [link.meeting for link in links if link.meeting is not None]
    data = {
        "meetings": [
            {
                "id": meeting.id,
                "title": meeting.title,
                "status": meeting.status,
                "created_at": _iso(meeting.created_at),
                "has_transcript": bool((meeting.transcript or "").strip()),
                "has_minutes": bool((meeting.minutes_of_meeting or "").strip()),
            }
            for meeting in meetings
        ]
    }
    return {"ok": True, "data": data, "sources": [_meeting_source(meeting) for meeting in meetings]}


def execute_tool(name: str, arguments: dict, project: Project) -> dict:
    arguments = arguments if isinstance(arguments, dict) else {}
    try:
        if name == "search_project_knowledge":
            return _search_project_knowledge(project, arguments)
        if name == "get_project_summary":
            return _get_project_summary(project)
        if name == "list_tasks":
            return _list_tasks(project, arguments)
        if name == "get_schedule":
            return _get_schedule(project)
        if name == "simulate_schedule":
            return _simulate_schedule(project, arguments)
        if name == "list_meetings":
            return _list_meetings(project)
        return {"ok": False, "error": f"Unknown tool: {name}"}
    except Exception as exc:  # Tools must never crash the agent request.
        return {"ok": False, "error": f"Tool {name} failed: {exc}"}


