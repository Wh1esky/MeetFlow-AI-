"""LangGraph nodes for the high-risk proposal workflow.

The graph nodes own flow control. PydanticAI is only used inside a node for
bounded structured extraction when deterministic parsing cannot fill required
slots; it never receives a write tool. Proposal persistence is performed by a
deterministic node through the existing proposal service.
"""
from __future__ import annotations

import json
import logging
import re
import time
from datetime import date
from types import SimpleNamespace
from typing import Any

from sqlalchemy.exc import IntegrityError

from app.action_center import Project, ProjectMeeting, ProjectTask
from app.assistant.agent.deps import ProjectAgentDeps
from app.assistant.agent.intent_schema import classify_intent
from app.assistant.agent.retry import ToolCallFailed, call_with_retry
from app.assistant.agent.skills import skill_for_intent
from app.assistant.agent.sources import SourceRegistry
from app.assistant.workflow.state import (
    PLANNED_NODES,
    ProposalWorkflowState,
    SlotExtractionOutput,
)
from app.assistant.models import AssistantMessage, AssistantProposal
from app.assistant.proposals import (
    TASK_STATUSES, normalise_proposals, proposal_fingerprint,
)
from app.extensions import db
from app.models import Meeting

LOGGER = logging.getLogger(__name__)

_MEETING_ID_RE = re.compile(r"\bmeeting\s*(?:id\s*)?[#:]?\s*(\d+)\b", re.IGNORECASE)
_TASK_ID_RE = re.compile(r"\btask\s*(?:id\s*)?[#:]?\s*(\d+)\b", re.IGNORECASE)
_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_QUOTED_RE = re.compile(r"['\"]([^'\"]{2,240})['\"]")
_DURATION_RE = re.compile(
    r"(?:taking|takes|duration|for)\s+(\d+)\s+(?:working\s+)?days?",
    re.IGNORECASE,
)
_DAYS_RE = re.compile(r"\b(\d+)\s+(?:working\s+)?days?\b", re.IGNORECASE)
_OWNER_PATTERNS = (
    re.compile(
        r"assigned to\s+([^,.;\n]+?)(?=\s*(?:,|\.|;|\n|$|\btaking\b|\bduration\b|\bdeadline\b|\bwith\b))",
        re.IGNORECASE,
    ),
    re.compile(r"\bowner\s+(?:is\s+)?([^,.;\n]+)", re.IGNORECASE),
    re.compile(r"分配给\s*([^，。；\n]+)"),
)
_TASK_TITLE_PATTERNS = (
    re.compile(r"marking\s+(?:the\s+)?(.+?)\s+task(?:\s+as|\s+to|\s*[,.;]|$)", re.IGNORECASE),
    re.compile(r"(?:update|change)\s+(?:the\s+)?(.+?)\s+task", re.IGNORECASE),
    re.compile(r"task\s+named\s+['\"](.+?)['\"]", re.IGNORECASE),
)
_NEW_TITLE_PATTERNS = (
    re.compile(r"named\s+['\"]([^'\"]+)['\"]", re.IGNORECASE),
    re.compile(r"called\s+['\"]([^'\"]+)['\"]", re.IGNORECASE),
    re.compile(
        r"(?:named|called)\s+(.+?)(?=\s+(?:assigned|taking|duration|deadline|with)\b|[,.;]|$)",
        re.IGNORECASE,
    ),
)
_EVIDENCE_MARKERS = (
    "based on", "according to", "from the project", "project records",
    "依据", "根据", "参考",
)
_MISSING_MESSAGES = {
    "title": "What should the new task be called? Please include a title.",
    "task": "Which task do you want to update? Please include the task title or id.",
    "change": "What change should I propose for this task?",
    "meeting_id": "Which meeting do you want to link? Please include the meeting id.",
}


def _finish(
    state: ProposalWorkflowState,
    node: str,
    started: float,
    *,
    status: str = "ok",
    detail: dict | None = None,
    **fields: Any,
) -> dict:
    event = {
        "node": node,
        "status": status,
        "duration_ms": round((time.perf_counter() - started) * 1000, 1),
        "detail": detail or {},
    }
    update = {"node_history": [*state.node_history, event]}
    update.update(fields)
    return update


def _error(
    state: ProposalWorkflowState,
    node: str,
    started: float,
    message: str,
    **fields: Any,
) -> dict:
    LOGGER.warning(
        "assistant workflow node failed: node=%s error=%s", node, message,
    )
    return _finish(
        state, node, started, status="error", detail={"error": message},
        error=message, **fields,
    )


def _registry_from_state(state: ProposalWorkflowState) -> SourceRegistry:
    registry = SourceRegistry()
    for source in state.sources or []:
        if isinstance(source, dict):
            registry.register(source)
    return registry


def _deps(
    state: ProposalWorkflowState,
    *,
    registry: SourceRegistry | None = None,
    proposal_ids: list[int] | None = None,
) -> ProjectAgentDeps:
    return ProjectAgentDeps(
        user_id=state.user_id,
        project_id=state.project_id,
        conversation_id=state.conversation_id or 0,
        request_id=state.request_id,
        meeting_id=state.meeting_id,
        sources=registry or _registry_from_state(state),
        proposal_ids=list(proposal_ids or []),
        skill_name=state.skill_name,
    )


def _merge_usage(current: dict[str, int], addition: dict[str, int]) -> dict[str, int]:
    keys = (
        "requests", "input_tokens", "output_tokens", "total_tokens",
        "cache_read_tokens", "cache_write_tokens",
    )
    return {
        key: int(current.get(key, 0) or 0) + int(addition.get(key, 0) or 0)
        for key in keys
    }


def _record_tool(
    state: ProposalWorkflowState,
    name: str,
    arguments: dict,
    result: dict | None,
    *,
    ok: bool | None = None,
    proposal_id: int | None = None,
    idempotent: bool = False,
    attempts: int = 1,
) -> list[dict]:
    result = result or {}
    if ok is None:
        ok = bool(result.get("ok", True))
    call = {
        "name": name,
        "arguments": arguments or {},
        "ok": bool(ok),
        "outcome": "success" if ok else "error",
        "source_refs": [
            source.get("ref") for source in (result.get("sources") or [])
            if isinstance(source, dict) and source.get("ref")
        ],
    }
    if proposal_id is not None:
        call["proposal_id"] = proposal_id
    elif result.get("proposal_id") is not None:
        call["proposal_id"] = result["proposal_id"]
    if idempotent:
        call["idempotent"] = True
    if attempts > 1:
        call["attempts"] = attempts
    return [*state.tool_calls, call]


_ToolCallFailed = ToolCallFailed


def _call_read_tool(fn, *, attempts: int = 2):
    """Call one read tool with transient classification and backoff."""
    return call_with_retry(fn, max_attempts=attempts)


def _detect_task_kind(question: str) -> str:
    text = (question or "").casefold()
    if any(marker in text for marker in (
        "new task", "create a task", "create task", "add a task", "add task",
        "named task", "called task",
    )):
        return "new_task"
    if any(marker in text for marker in (
        "marking", "mark the", "mark as", "change", "update", "deadline",
        "completed", "complete", "in progress", "cancelled", "status",
        "owner", "assign",
    )):
        return "task_update"
    return "new_task"


def _detect_status(question: str) -> str | None:
    text = (question or "").casefold()
    if any(marker in text for marker in ("completed", "complete", "done", "finished", "完成")):
        return "completed"
    if any(marker in text for marker in ("in progress", "in_progress", "started", "进行中")):
        return "in_progress"
    if any(marker in text for marker in ("cancelled", "canceled", "cancel", "取消")):
        return "cancelled"
    if any(marker in text for marker in ("pending", "not started", "待办")):
        return "pending"
    return None


def _extract_owner(question: str) -> str | None:
    for pattern in _OWNER_PATTERNS:
        match = pattern.search(question or "")
        if match:
            owner = match.group(1).strip(" \t-*")
            if owner:
                return owner
    return None


def _extract_duration(question: str) -> int | None:
    match = _DURATION_RE.search(question or "")
    if not match:
        match = _DAYS_RE.search(question or "")
    if not match:
        return None
    try:
        value = int(match.group(1))
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def _extract_deadline(question: str) -> str | None:
    match = _DATE_RE.search(question or "")
    return match.group(1) if match else None


def _clean_title(value: str | None) -> str | None:
    text = " ".join((value or "").split()).strip(" \t-*'\"")
    if text[:4].casefold() == "the ":
        text = text[4:].strip()
    return text or None


def _deterministic_slots(question: str, proposal_kind: str) -> tuple[dict, dict]:
    text = question or ""
    slots: dict[str, Any] = {}
    changes: dict[str, Any] = {}
    if proposal_kind == "meeting_link":
        match = _MEETING_ID_RE.search(text)
        if match:
            slots["meeting_id"] = int(match.group(1))
        return slots, changes
    if proposal_kind == "new_task":
        for pattern in _NEW_TITLE_PATTERNS:
            match = pattern.search(text)
            if match:
                slots["title"] = _clean_title(match.group(1))
                if slots["title"]:
                    break
        if not slots.get("title"):
            quoted = _QUOTED_RE.search(text)
            if quoted:
                slots["title"] = _clean_title(quoted.group(1))
        owner = _extract_owner(text)
        if owner:
            slots["owner"] = owner
        duration = _extract_duration(text)
        if duration is not None:
            slots["duration_days"] = duration
        deadline = _extract_deadline(text)
        if deadline:
            slots["deadline_date"] = deadline
        return slots, changes
    # task_update
    task_id_match = _TASK_ID_RE.search(text)
    if task_id_match:
        slots["task_id"] = int(task_id_match.group(1))
    for pattern in _TASK_TITLE_PATTERNS:
        match = pattern.search(text)
        if match:
            title = _clean_title(match.group(1))
            if title and not title.casefold().startswith("task "):
                slots["task_title"] = title
                break
    status = _detect_status(text)
    if status:
        changes["status"] = status
    deadline = _extract_deadline(text)
    if deadline:
        changes["deadline_date"] = deadline
    owner = _extract_owner(text)
    if owner and any(marker in text.casefold() for marker in (
        "owner", "assign", "assigned", "change the owner",
    )):
        changes["owner"] = owner
    duration = _extract_duration(text)
    if duration is not None and any(marker in text.casefold() for marker in (
        "duration", "takes", "taking",
    )):
        changes["duration_days"] = duration
    return slots, changes


def _required_missing(state: ProposalWorkflowState) -> list[str]:
    kind = state.proposal_kind
    if kind == "new_task":
        return [] if state.slots.get("title") else ["title"]
    if kind == "task_update":
        missing = []
        if not state.slots.get("task_id") and not state.slots.get("task_title"):
            missing.append("task")
        if not state.changes:
            missing.append("change")
        return missing
    if kind == "meeting_link":
        return [] if state.slots.get("meeting_id") else ["meeting_id"]
    return ["proposal"]


def _conversation_history(conversation_id: int | None) -> str:
    if not conversation_id:
        return ""
    rows = (
        AssistantMessage.query
        .filter_by(conversation_id=conversation_id)
        .order_by(AssistantMessage.id.desc())
        .limit(8)
        .all()
    )
    rows.reverse()
    return "\n".join(
        f"{row.role}: {(row.content or '')[:800]}"
        for row in rows
    )[:4000]


def _extract_with_model(state: ProposalWorkflowState) -> tuple[SlotExtractionOutput | None, dict, bool]:
    """PydanticAI fallback used only when deterministic parsing misses fields."""
    try:
        from pydantic_ai import Agent

        from app import settings
        from app.assistant.agent.runtime import _load_model, _model_settings, _usage_dict

        snapshot = settings.snapshot()
        model = _load_model(snapshot)
        agent = Agent(
            model,
            output_type=SlotExtractionOutput,
            instructions=(
                "Extract structured proposal fields from the latest user request. "
                "Do not invent required values. Return null for unknown fields. "
                "status must be one of pending/in_progress/completed/cancelled. "
                "deadline_date must be YYYY-MM-DD. If the request is ambiguous, "
                "leave fields null and put a short clarification in clarification. "
                "Never create proposals or perform writes."
            ),
            model_settings=_model_settings(snapshot),
            retries=1,
        )
        history = _conversation_history(state.conversation_id)
        prompt = (
            f"Question: {state.question}\n"
            f"Target kind: {state.target_kind or ''}\n"
            f"Proposal kind hint: {state.proposal_kind or ''}\n"
            f"Recent conversation:\n{history}\n"
        )
        result = agent.run_sync(prompt)
        output = result.output
        if not isinstance(output, SlotExtractionOutput):
            return None, {}, False
        return output, _usage_dict(result.usage), True
    except Exception as exc:
        # No provider, validation failure or timeout: the deterministic parser
        # remains the source of truth and the graph will clarify if still missing.
        LOGGER.warning(
            "slot extraction fallback failed: %s: %s",
            type(exc).__name__, exc,
        )
        return None, {}, False


def _merge_model_output(state: ProposalWorkflowState, output: SlotExtractionOutput) -> None:
    slots = dict(state.slots)
    changes = dict(state.changes)
    if output.proposal_kind and not state.proposal_kind:
        state.proposal_kind = output.proposal_kind
    if output.task_id is not None and not slots.get("task_id"):
        slots["task_id"] = output.task_id
    if output.task_title and not slots.get("task_title"):
        slots["task_title"] = _clean_title(output.task_title)
    if output.title and not slots.get("title"):
        slots["title"] = _clean_title(output.title)
    if output.owner and not slots.get("owner"):
        slots["owner"] = output.owner
    if output.duration_days is not None and not slots.get("duration_days"):
        slots["duration_days"] = output.duration_days
    if output.deadline_date and not slots.get("deadline_date"):
        slots["deadline_date"] = output.deadline_date.isoformat()
    if output.meeting_id is not None and not slots.get("meeting_id"):
        slots["meeting_id"] = output.meeting_id
    if output.status and not changes.get("status"):
        changes["status"] = output.status
    state.slots = slots
    state.changes = changes
    if output.clarification and not state.clarification_reason:
        state.clarification_reason = output.clarification


# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------

def classify_intent_node(state: ProposalWorkflowState) -> dict:
    started = time.perf_counter()
    try:
        intent = classify_intent(state.question)
        skill = skill_for_intent(intent)
        target_kind = (
            "task" if intent.domain == "task"
            else "meeting" if intent.domain == "meeting"
            else None
        )
        if target_kind is None or intent.action != "propose":
            return _error(
                state, "classify_intent", started,
                "This request does not match a proposal workflow.",
            )
        return _finish(
            state, "classify_intent", started,
            detail={"domain": intent.domain, "action": intent.action},
            intent=intent.model_dump(),
            skill_name=skill.name,
            target_kind=target_kind,
        )
    except Exception as exc:
        return _error(state, "classify_intent", started, f"{type(exc).__name__}: {exc}")


def extract_slots_node(state: ProposalWorkflowState) -> dict:
    started = time.perf_counter()
    try:
        if state.target_kind == "meeting":
            proposal_kind = "meeting_link"
        else:
            proposal_kind = _detect_task_kind(state.question)
        slots, changes = _deterministic_slots(state.question, proposal_kind)
        state.proposal_kind = proposal_kind
        state.slots = slots
        state.changes = changes
        missing = _required_missing(state)
        usage = dict(state.usage)
        used_model = False
        if missing:
            output, model_usage, used_model = _extract_with_model(state)
            if output is not None:
                _merge_model_output(state, output)
                usage = _merge_usage(usage, model_usage)
                missing = _required_missing(state)
        if missing:
            return _finish(
                state, "extract_slots", started,
                status="clarify",
                detail={"missing": missing, "model_extraction": used_model},
                proposal_kind=state.proposal_kind,
                slots=state.slots,
                changes=state.changes,
                missing_slots=missing,
                clarification_reason=state.clarification_reason,
                usage=usage,
            )
        return _finish(
            state, "extract_slots", started,
            detail={"proposal_kind": state.proposal_kind, "model_extraction": used_model},
            proposal_kind=state.proposal_kind,
            slots=state.slots,
            changes=state.changes,
            missing_slots=[],
            usage=usage,
            retries=state.retries + (1 if used_model else 0),
        )
    except Exception as exc:
        return _error(state, "extract_slots", started, f"{type(exc).__name__}: {exc}")


def _find_task(state: ProposalWorkflowState) -> tuple[ProjectTask | None, str | None]:
    project = db.session.get(Project, state.project_id)
    if project is None:
        return None, "Project not found."
    if state.slots.get("task_id") is not None:
        try:
            task_id = int(state.slots["task_id"])
        except (TypeError, ValueError):
            return None, "Invalid task id."
        task = ProjectTask.query.filter_by(id=task_id, project_id=project.id).first()
        if task is None:
            return None, f"Task {task_id} was not found in this project."
        return task, None
    title = _clean_title(state.slots.get("task_title"))
    if not title:
        return None, "Which task do you want to update? Please include the task title or id."
    title_norm = title.casefold()
    tasks = ProjectTask.query.filter_by(project_id=project.id).all()
    exact = [task for task in tasks if (task.title or "").strip().casefold() == title_norm]
    if len(exact) == 1:
        return exact[0], None
    partial = [
        task for task in tasks
        if title_norm in (task.title or "").casefold()
        or (task.title or "").casefold() in title_norm
    ]
    if len(partial) == 1:
        return partial[0], None
    if exact or partial:
        names = ", ".join(
            f'"{task.title}" (#{task.id})' for task in (exact or partial)[:5]
        )
        return None, f"More than one task matches. Which one do you mean: {names}?"
    return None, f'Task "{title}" was not found in this project.'


def load_target_node(state: ProposalWorkflowState) -> dict:
    started = time.perf_counter()
    try:
        if state.proposal_kind == "new_task":
            return _finish(
                state, "load_target", started,
                detail={"skipped": True, "reason": "new task has no existing target"},
                target_available=True,
            )
        if state.proposal_kind == "task_update":
            task, error = _find_task(state)
            if error or task is None:
                return _finish(
                    state, "load_target", started,
                    status="clarify",
                    detail={"error": error},
                    target_available=False,
                    clarification_reason=error,
                )
            registry = _registry_from_state(state)
            from app.assistant.tools import _task_source

            source = registry.register(_task_source(task))
            return _finish(
                state, "load_target", started,
                detail={"task_id": task.id, "title": task.title},
                target_id=task.id,
                target_title=task.title,
                target_available=True,
                sources=registry.all(),
                evidence_refs=[source["ref"]] if source else [],
            )
        # meeting_link
        try:
            meeting_id = int(state.slots.get("meeting_id"))
        except (TypeError, ValueError):
            return _finish(
                state, "load_target", started, status="clarify",
                target_available=False,
                clarification_reason=_MISSING_MESSAGES["meeting_id"],
            )
        from app.assistant.agent.tools import get_meeting_candidate

        registry = _registry_from_state(state)
        deps = _deps(state, registry=registry)
        candidate = SimpleNamespace(deps=deps)
        try:
            tool_result, attempts = _call_read_tool(
                lambda: get_meeting_candidate(candidate, meeting_id),
            )
        except _ToolCallFailed as exc:
            tool_calls = _record_tool(
                state, "get_meeting_candidate", {"meeting_id": meeting_id},
                {"ok": False}, ok=False, attempts=exc.attempts,
            )
            return _error(
                state, "load_target", started, str(exc),
                tool_calls=tool_calls,
                retries=state.retries + exc.attempts - 1,
            )
        tool_calls = _record_tool(
            state, "get_meeting_candidate", {"meeting_id": meeting_id}, tool_result,
            attempts=attempts,
        )
        retries = state.retries + attempts - 1
        if not tool_result.get("ok"):
            return _error(
                state, "load_target", started,
                tool_result.get("error") or "Meeting candidate lookup failed.",
                tool_calls=tool_calls,
                retries=retries,
            )
        data = tool_result.get("data") or {}
        sources = registry.all()
        if not data.get("available"):
            reason = data.get("reason")
            if reason == "not_found":
                message = f"Meeting {meeting_id} was not found for this project."
            elif reason == "already_linked_to_project":
                message = "This meeting is already linked to this project."
            elif reason == "already_linked_to_other_project":
                message = "This meeting already belongs to another project."
            else:
                message = "This meeting cannot be linked to this project."
            return _finish(
                state, "load_target", started, status="clarify",
                detail={"reason": reason},
                target_available=False,
                clarification_reason=message,
                tool_calls=tool_calls,
                retries=retries,
            )
        meeting = data.get("meeting") or {}
        refs = [
            source.get("ref") for source in tool_result.get("sources") or []
            if isinstance(source, dict) and source.get("ref")
        ]
        return _finish(
            state, "load_target", started,
            detail={"meeting_id": meeting.get("id"), "title": meeting.get("title")},
            target_id=meeting.get("id"),
            target_title=meeting.get("title"),
            target_available=True,
            sources=sources,
            evidence_refs=refs,
            tool_calls=tool_calls,
            retries=retries,
        )
    except Exception as exc:
        return _error(state, "load_target", started, f"{type(exc).__name__}: {exc}")


def retrieve_evidence_node(state: ProposalWorkflowState) -> dict:
    started = time.perf_counter()
    try:
        if state.sources:
            return _finish(
                state, "retrieve_evidence", started,
                detail={"reused_refs": state.evidence_refs},
            )
        # New tasks normally need no evidence. If the request explicitly asks
        # to base the proposal on project records, allow one bounded read search.
        text = state.question.casefold()
        if not any(marker in text for marker in _EVIDENCE_MARKERS):
            return _finish(
                state, "retrieve_evidence", started,
                detail={"skipped": True, "reason": "no evidence required"},
            )
        from app.assistant.agent.tools import search_project_knowledge

        registry = _registry_from_state(state)
        deps = _deps(state, registry=registry)
        context = SimpleNamespace(deps=deps)
        try:
            result, attempts = _call_read_tool(
                lambda: search_project_knowledge(
                    context, state.question[:300], top_k=3,
                ),
            )
        except _ToolCallFailed as exc:
            tool_calls = _record_tool(
                state, "search_project_knowledge",
                {"query": state.question[:300], "top_k": 3},
                {"ok": False}, ok=False, attempts=exc.attempts,
            )
            return _finish(
                state, "retrieve_evidence", started,
                detail={
                    "degraded": True,
                    "error": str(exc),
                    "reason": "optional evidence search failed after retries",
                },
                tool_calls=tool_calls,
                retries=state.retries + exc.attempts - 1,
            )
        tool_calls = _record_tool(
            state, "search_project_knowledge",
            {"query": state.question[:300], "top_k": 3}, result,
            attempts=attempts,
        )
        retries = state.retries + attempts - 1
        if not result.get("ok"):
            return _finish(
                state, "retrieve_evidence", started,
                detail={
                    "degraded": True,
                    "error": result.get("error") or "Evidence search failed.",
                    "reason": "optional evidence search failed; continuing without it",
                },
                tool_calls=tool_calls,
                retries=retries,
            )
        refs = [
            source.get("ref") for source in result.get("sources") or []
            if isinstance(source, dict) and source.get("ref")
        ]
        return _finish(
            state, "retrieve_evidence", started,
            detail={"search_refs": refs},
            sources=registry.all(),
            evidence_refs=refs,
            tool_calls=tool_calls,
            retries=retries,
        )
    except Exception as exc:
        return _error(state, "retrieve_evidence", started, f"{type(exc).__name__}: {exc}")


def validate_evidence_node(state: ProposalWorkflowState) -> dict:
    started = time.perf_counter()
    try:
        reason = None
        if state.proposal_kind == "new_task":
            if not state.slots.get("title"):
                reason = _MISSING_MESSAGES["title"]
        elif state.proposal_kind == "task_update":
            if state.target_id is None:
                reason = "The task to update could not be resolved."
            elif not state.changes:
                reason = _MISSING_MESSAGES["change"]
            elif not _source_has_target(
                state, target_type="task", target_id=state.target_id,
            ):
                reason = "There is no evidence for the task being proposed for update."
            else:
                for key, value in state.changes.items():
                    if key == "status" and value not in TASK_STATUSES:
                        reason = "The requested task status is not valid."
                        break
                    if key == "duration_days":
                        try:
                            if int(value) <= 0:
                                raise ValueError
                        except (TypeError, ValueError):
                            reason = "Duration must be a positive number of working days."
                            break
                    if key == "deadline_date":
                        try:
                            date.fromisoformat(str(value))
                        except (TypeError, ValueError):
                            reason = "Deadline date must be YYYY-MM-DD."
                            break
        elif state.proposal_kind == "meeting_link":
            meeting_id = state.target_id or state.slots.get("meeting_id")
            project = db.session.get(Project, state.project_id)
            meeting = db.session.get(Meeting, meeting_id) if meeting_id else None
            if meeting is None:
                reason = f"Meeting {meeting_id} was not found for this project."
            elif project is None or meeting.user_id != project.user_id:
                reason = "The meeting does not belong to the project owner."
            elif not _source_has_target(
                state, target_type="meeting", target_id=meeting.id,
            ):
                reason = "The meeting proposal has no meeting evidence."
            elif ProjectMeeting.query.filter_by(
                project_id=state.project_id, meeting_id=meeting.id,
            ).first() is not None:
                reason = "This meeting is already linked to this project."
            elif ProjectMeeting.query.filter_by(meeting_id=meeting.id).first() is not None:
                reason = "This meeting already belongs to another project."
        else:
            reason = "Unsupported proposal kind."
        if reason:
            return _finish(
                state, "validate_evidence", started,
                status="clarify",
                detail={"reason": reason},
                evidence_valid=False,
                evidence_error=reason,
                clarification_reason=reason,
            )
        return _finish(
            state, "validate_evidence", started,
            detail={"evidence_refs": state.evidence_refs},
            evidence_valid=True,
            evidence_error=None,
        )
    except Exception as exc:
        return _error(state, "validate_evidence", started, f"{type(exc).__name__}: {exc}")


def _source_has_target(
    state: ProposalWorkflowState,
    *,
    target_type: str,
    target_id: int,
) -> bool:
    refs = set(state.evidence_refs or [])
    for source in state.sources or []:
        if source.get("ref") not in refs:
            continue
        target = source.get("target") or {}
        if target.get("type") != target_type:
            continue
        if target_type == "task" and target.get("task_id") == target_id:
            return True
        if target_type == "meeting" and target.get("meeting_id") == target_id:
            return True
    return False


def draft_proposal_node(state: ProposalWorkflowState) -> dict:
    started = time.perf_counter()
    try:
        if state.proposal_kind == "new_task":
            title = state.slots.get("title")
            if not title:
                return _finish(
                    state, "draft_proposal", started, status="clarify",
                    missing_slots=["title"],
                    clarification_reason=_MISSING_MESSAGES["title"],
                )
            payload = {"kind": "new_task", "title": title}
            for key in ("owner", "duration_days", "deadline_date"):
                if state.slots.get(key) not in (None, ""):
                    payload[key] = state.slots[key]
        elif state.proposal_kind == "task_update":
            if state.target_id is None or not state.changes:
                return _finish(
                    state, "draft_proposal", started, status="clarify",
                    clarification_reason="The task update proposal is missing required fields.",
                )
            payload = {
                "kind": "task_update",
                "task_id": state.target_id,
                "changes": dict(state.changes),
            }
        elif state.proposal_kind == "meeting_link":
            if state.target_id is None:
                return _finish(
                    state, "draft_proposal", started, status="clarify",
                    clarification_reason=_MISSING_MESSAGES["meeting_id"],
                )
            payload = {"kind": "meeting_link", "meeting_id": state.target_id}
        else:
            return _error(state, "draft_proposal", started, "Unsupported proposal kind.")
        return _finish(
            state, "draft_proposal", started,
            detail={"kind": payload["kind"]},
            proposal_draft=payload,
        )
    except Exception as exc:
        return _error(state, "draft_proposal", started, f"{type(exc).__name__}: {exc}")


def _proposal_tool_name(kind: str) -> str:
    return {
        "new_task": "propose_new_task",
        "task_update": "propose_task_update",
        "meeting_link": "propose_meeting_link",
    }.get(kind, "propose")


def _proposal_trace_args(
    kind: str,
    payload: dict,
    evidence_refs: list[str],
) -> dict:
    if kind == "new_task":
        args = {
            "title": payload.get("title"),
            "owner": payload.get("owner"),
            "duration_days": payload.get("duration_days"),
            "deadline_date": payload.get("deadline_date"),
        }
    elif kind == "task_update":
        args = {
            "task_id": payload.get("task_id"),
            "changes": payload.get("changes") or {},
        }
    else:
        args = {"meeting_id": payload.get("meeting_id")}
    args["evidence_refs"] = list(evidence_refs or [])
    return args


def create_pending_proposal_node(state: ProposalWorkflowState) -> dict:
    started = time.perf_counter()
    tool_name = _proposal_tool_name(state.proposal_kind or "")
    trace_args = _proposal_trace_args(
        state.proposal_kind or "",
        state.proposal_draft or {},
        state.evidence_refs,
    )
    try:
        if not state.proposal_draft:
            return _error(state, "create_pending_proposal", started, "Proposal draft is missing.")
        project = db.session.get(Project, state.project_id)
        if project is None:
            return _error(state, "create_pending_proposal", started, "Project not found.")
        project_id = project.id
        registry = _registry_from_state(state)
        citation_numbers = []
        for ref in state.evidence_refs:
            source = registry.get(ref)
            if source is not None:
                index = source.get("index")
                if isinstance(index, int) and index not in citation_numbers:
                    citation_numbers.append(index)
        raw = {**state.proposal_draft, "citation_numbers": citation_numbers}
        normalised = normalise_proposals([raw], project, registry.all())
        if not normalised:
            tool_calls = _record_tool(
                state, tool_name, trace_args, {"ok": False}, ok=False,
            )
            return _error(
                state, "create_pending_proposal", started,
                "The proposal failed validation.",
                tool_calls=tool_calls,
            )
        entry = normalised[0]
        payload_json = json.dumps(
            entry.get("payload") or {}, ensure_ascii=False, default=str,
        )
        sources_json = json.dumps(
            entry.get("sources") or [], ensure_ascii=False, default=str,
        )
        fingerprint = proposal_fingerprint(
            entry["kind"], entry.get("payload") or {},
        )
        existing = None
        if state.request_id:
            existing = (
                AssistantProposal.query
                .filter_by(
                    project_id=project_id,
                    source_request_id=state.request_id,
                    kind=entry["kind"],
                    status="pending",
                )
                .first()
            )
        if existing is None and state.conversation_id is not None:
            existing = (
                AssistantProposal.query
                .filter_by(
                    conversation_id=state.conversation_id,
                    project_id=project_id,
                    kind=entry["kind"],
                    fingerprint=fingerprint,
                    status="pending",
                )
                .first()
            )
        if existing is not None:
            tool_calls = _record_tool(
                state, tool_name, trace_args, {"ok": True},
                proposal_id=existing.id, idempotent=True,
            )
            return _finish(
                state, "create_pending_proposal", started,
                detail={"proposal_id": existing.id, "idempotent": True},
                proposal_id=existing.id,
                idempotent_replay=True,
                tool_calls=tool_calls,
            )
        proposal = AssistantProposal(
            conversation_id=state.conversation_id,
            project_id=project_id,
            source_request_id=state.request_id or None,
            meeting_id=state.meeting_id,
            kind=entry["kind"],
            fingerprint=fingerprint,
            payload_json=payload_json,
            sources_json=sources_json,
            status="pending",
        )
        db.session.add(proposal)
        try:
            db.session.flush()
        except IntegrityError:
            db.session.rollback()
            existing = (
                AssistantProposal.query
                .filter_by(
                    project_id=project_id,
                    kind=entry["kind"],
                    fingerprint=fingerprint,
                    status="pending",
                )
                .first()
            )
            if existing is not None:
                tool_calls = _record_tool(
                    state, tool_name, trace_args, {"ok": True},
                    proposal_id=existing.id, idempotent=True,
                )
                return _finish(
                    state, "create_pending_proposal", started,
                    detail={"proposal_id": existing.id, "idempotent": True},
                    proposal_id=existing.id,
                    idempotent_replay=True,
                    tool_calls=tool_calls,
                )
            tool_calls = _record_tool(
                state, tool_name, trace_args, {"ok": False}, ok=False,
            )
            return _error(
                state, "create_pending_proposal", started,
                "A concurrent identical proposal could not be resolved.",
                tool_calls=tool_calls,
            )
        tool_calls = _record_tool(
            state, tool_name, trace_args, {"ok": True}, proposal_id=proposal.id,
        )
        return _finish(
            state, "create_pending_proposal", started,
            detail={"proposal_id": proposal.id, "idempotent": False},
            proposal_id=proposal.id,
            idempotent_replay=False,
            tool_calls=tool_calls,
        )
    except Exception as exc:
        db.session.rollback()
        return _error(
            state, "create_pending_proposal", started,
            f"{type(exc).__name__}: {exc}",
        )


def return_pending_node(state: ProposalWorkflowState) -> dict:
    started = time.perf_counter()
    try:
        kind = state.proposal_kind
        payload = state.proposal_draft or {}
        citations = [
            int(source["index"]) for source in state.sources
            if source.get("ref") in set(state.evidence_refs)
            and isinstance(source.get("index"), int)
        ]
        citations = list(dict.fromkeys(citations))
        marker = "".join(f"[{index}]" for index in citations)
        citation_text = f" {marker}" if marker else ""
        if kind == "new_task":
            title = payload.get("title") or state.slots.get("title")
            answer = (
                f"I prepared a pending proposal to create the task \"{title}\". "
                f"Use Accept/Reject to confirm it.{citation_text}"
            )
        elif kind == "task_update":
            title = state.target_title or f"task #{state.target_id}"
            changes = payload.get("changes") or state.changes
            summary = ", ".join(
                f"{key}={value}" for key, value in changes.items()
            )
            answer = (
                f"I prepared a pending proposal to update task \"{title}\""
                f"{f' ({summary})' if summary else ''}. "
                f"Use Accept/Reject to confirm it.{citation_text}"
            )
        else:
            title = state.target_title or f"meeting #{state.target_id}"
            answer = (
                f"I prepared a pending proposal to link meeting \"{title}\" "
                f"to this project. Use Accept/Reject to confirm it.{citation_text}"
            )
        return _finish(
            state, "return_pending", started,
            detail={"proposal_id": state.proposal_id},
            outcome="pending",
            answer=answer,
            citations=citations,
        )
    except Exception as exc:
        return _error(state, "return_pending", started, f"{type(exc).__name__}: {exc}")


def return_clarification_node(state: ProposalWorkflowState) -> dict:
    started = time.perf_counter()
    try:
        reason = state.clarification_reason
        if not reason:
            if state.missing_slots:
                reason = " ".join(
                    _MISSING_MESSAGES.get(item, f"Please provide {item}.")
                    for item in state.missing_slots
                )
            else:
                reason = "Please clarify the proposal request."
        return _finish(
            state, "return_clarification", started,
            detail={"reason": reason, "missing_slots": state.missing_slots},
            outcome="clarify",
            answer=reason,
            citations=[],
            sources=[],
        )
    except Exception as exc:
        return _error(state, "return_clarification", started, f"{type(exc).__name__}: {exc}")


def return_error_node(state: ProposalWorkflowState) -> dict:
    started = time.perf_counter()
    message = state.error or "The proposal workflow failed."
    return _finish(
        state, "return_error", started,
        detail={"error": message},
        outcome="error",
        answer=f"I couldn't complete that proposal: {message}",
        citations=[],
        sources=[],
        error=message,
    )


# ---------------------------------------------------------------------------
# Conditional edges
# ---------------------------------------------------------------------------

def _has_error(state: ProposalWorkflowState) -> bool:
    return bool(state.error)


def after_classify(state: ProposalWorkflowState) -> str:
    return "return_error" if _has_error(state) else "extract_slots"


def after_extract(state: ProposalWorkflowState) -> str:
    if _has_error(state):
        return "return_error"
    if state.missing_slots:
        return "return_clarification"
    return "load_target"


def after_load(state: ProposalWorkflowState) -> str:
    if _has_error(state):
        return "return_error"
    if state.target_available is False:
        return "return_clarification"
    return "retrieve_evidence"


def after_validate(state: ProposalWorkflowState) -> str:
    if _has_error(state):
        return "return_error"
    if state.evidence_valid is not True:
        return "return_clarification"
    return "draft_proposal"


def after_draft(state: ProposalWorkflowState) -> str:
    if _has_error(state):
        return "return_error"
    if not state.proposal_draft or state.missing_slots:
        return "return_clarification"
    return "create_pending_proposal"


def after_create(state: ProposalWorkflowState) -> str:
    if _has_error(state):
        return "return_error"
    if state.proposal_id is None:
        return "return_error"
    return "return_pending"


def planned_nodes() -> list[str]:
    return list(PLANNED_NODES)
