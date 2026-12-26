"""PydanticAI run loop and result conversion for the Project Assistant."""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict
from typing import Any

# Keep local logs and test output free of the framework banner.
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
os.environ.setdefault("PYDANTIC_AI_NO_VERSION_CHECK", "1")

from flask import current_app
from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.usage import UsageLimits

from app.extensions import db
from app.models import Meeting, User
from app.action_center import Project, ProjectMeeting
from app.assistant.agent.deps import ProjectAgentDeps
from app.assistant.agent.context import RECENT_MESSAGE_LIMIT, conversation_summary
from app.assistant.agent.evidence import prune_answer_citations, verify_claim_citations
from app.assistant.agent.instructions import build_instructions
from app.assistant.agent.intent import precheck_message
from app.assistant.agent.intent_schema import classify_intent
from app.assistant.agent.memory import (
    build_memory_capabilities, memory_read_needed, memory_requested,
)
from app.assistant.agent.memory_layers import WorkingMemory
from app.assistant.agent.mcp_boundary import McpServerRegistry, build_project_context_manifest
from app.assistant.agent.policy import build_tool_policy
from app.assistant.agent.planning import build_plan, evidence_search_limit
from app.assistant.agent.skills import skill_for_intent
from app.assistant.agent.sources import build_source_url
from app.assistant.agent.trace import runtime_workflow_trace
from app.assistant.agent.tools import READ_TOOLS
from app.assistant.cancellation import RequestCancelled, ensure_not_cancelled
from app.assistant.models import AssistantMessage


class AssistantAgentError(RuntimeError):
    """A user-facing failure while running the PydanticAI assistant."""


class AssistantAnswer(BaseModel):
    """The final structured answer and the source indexes it cites."""

    answer: str
    citations: list[int] = []


_KNOWN_MEMORY_TOOLS = {"read_memory", "search_memory", "write_memory", "delete_memory"}
_TOOL_NAMES = {tool.__name__ for tool in READ_TOOLS} | _KNOWN_MEMORY_TOOLS
_MAX_HISTORY_MESSAGES = RECENT_MESSAGE_LIMIT


def _load_model(snapshot: dict) -> OpenAIChatModel:
    base_url = (snapshot.get("llm_base_url") or "").strip()
    api_key = (snapshot.get("llm_api_key") or "").strip()
    model_name = (snapshot.get("llm_model") or "").strip()
    if not base_url or not api_key or not model_name:
        raise AssistantAgentError("The LLM provider is not configured.")
    provider = OpenAIProvider(base_url=base_url, api_key=api_key)
    return OpenAIChatModel(model_name, provider=provider)


def _model_settings(snapshot: dict) -> dict[str, Any]:
    def number(key: str, default):
        value = snapshot.get(key)
        try:
            return type(default)(value) if value not in (None, "") else default
        except (TypeError, ValueError):
            return default

    return {
        "temperature": number("llm_temperature", 0.2),
        "max_tokens": number("llm_max_output_tokens", 4000),
        "timeout": number("llm_timeout_seconds", 300.0),
    }


def _build_message_history(conversation_id: int) -> list:
    rows = (
        AssistantMessage.query
        .filter_by(conversation_id=conversation_id)
        .order_by(AssistantMessage.id.desc())
        .limit(_MAX_HISTORY_MESSAGES)
        .all()
    )
    rows.reverse()
    history = []
    for row in rows:
        content = (row.content or "").strip()
        if not content:
            continue
        if row.role == "user":
            history.append(ModelRequest(parts=[UserPromptPart(content=content)]))
        elif row.role == "assistant":
            history.append(ModelResponse(parts=[TextPart(content=content)]))
    return history


def _tool_trace(result) -> list[dict[str, Any]]:
    trace = []
    by_call: dict[str, dict[str, Any]] = {}
    for message in result.all_messages():
        if isinstance(message, ModelResponse):
            for part in message.parts:
                if not isinstance(part, ToolCallPart) or part.tool_name not in _TOOL_NAMES:
                    continue
                arguments = part.args
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except (TypeError, ValueError):
                        arguments = {"raw": arguments}
                item = {
                    "name": part.tool_name,
                    "arguments": arguments or {},
                    "outcome": "pending",
                }
                trace.append(item)
                by_call[part.tool_call_id] = item
        elif isinstance(message, ModelRequest):
            for part in message.parts:
                if not isinstance(part, ToolReturnPart):
                    continue
                item = by_call.get(part.tool_call_id)
                if item is None:
                    continue
                item["outcome"] = part.outcome
                content = part.content
                if isinstance(content, dict):
                    if "ok" in content:
                        item["ok"] = bool(content.get("ok"))
                    if content.get("policy_stop"):
                        item["policy_stop"] = True
                    if content.get("error"):
                        item["error"] = str(content.get("error"))[:500]
                    if content.get("proposal_id") is not None:
                        item["proposal_id"] = content.get("proposal_id")
                    sources = content.get("sources")
                    if isinstance(sources, list):
                        item["source_refs"] = [
                            source.get("ref") for source in sources
                            if isinstance(source, dict) and source.get("ref")
                        ]
                else:
                    item["ok"] = part.outcome == "success"
    return trace


def _citation_values(value) -> list[int]:
    result = []
    for item in value or []:
        if isinstance(item, bool):
            continue
        try:
            number = int(item)
        except (TypeError, ValueError):
            continue
        if number not in result:
            result.append(number)
    return result


def _answer_citation_indexes(answer: str, declared: list[int]) -> list[int]:
    """Prefer citations actually used in the answer over extra declarations.

    Models sometimes return a broad citation list while only referencing a
    subset in the answer. Counting those unused entries lowers citation
    precision and makes the evidence trail less precise.
    """
    markers = []
    for match in re.findall(r"\[(\d+)\]", answer or ""):
        number = int(match)
        if number not in markers:
            markers.append(number)
    return markers or list(dict.fromkeys(declared))


def _usage_dict(usage) -> dict[str, int]:
    return {
        "requests": int(getattr(usage, "requests", 0) or 0),
        "input_tokens": int(getattr(usage, "input_tokens", 0) or 0),
        "output_tokens": int(getattr(usage, "output_tokens", 0) or 0),
        "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
        "cache_read_tokens": int(getattr(usage, "cache_read_tokens", 0) or 0),
        "cache_write_tokens": int(getattr(usage, "cache_write_tokens", 0) or 0),
    }


def _run_context(project_id: int, meeting_id: int | None, user_id: int) -> tuple[Project, Meeting | None]:
    project = db.session.get(Project, project_id)
    if project is None:
        raise AssistantAgentError("Project not found.")
    user = db.session.get(User, user_id)
    if user is None or (not user.is_admin and project.user_id != user.id):
        raise AssistantAgentError("You do not have access to this project.")
    meeting = None
    if meeting_id is not None:
        link = ProjectMeeting.query.filter_by(project_id=project_id, meeting_id=meeting_id).first()
        if link is None or link.meeting is None:
            raise AssistantAgentError("Meeting not found in this project.")
        meeting = link.meeting
    return project, meeting


def _preferred_meeting_source(question: str, project: Project | None = None) -> str | None:
    text = (question or "").casefold()
    if "transcript" in text or "转写" in text:
        return "meeting_transcript"
    if "minutes" in text or "notes" in text or "纪要" in text:
        return "meeting_minutes"
    speech_markers = (
        "mentioned", "said", "stated", "discussed", "what did", "what was said",
        "提及", "说过", "讨论",
    )
    if project is not None and any(marker in text for marker in speech_markers):
        for link in ProjectMeeting.query.filter_by(project_id=project.id).all():
            title = ((link.meeting.title if link.meeting else "") or "").casefold()
            if title and title in text:
                return "meeting_transcript"
    return None


def run_pydantic_agent(
    *,
    project_id: int,
    meeting_id: int | None,
    conversation_id: int,
    user_id: int,
    question: str,
    request_id: str = "",
) -> dict[str, Any]:
    """Run one PydanticAI agent turn and return content ready for persistence."""
    question = (question or "").strip()
    if not question:
        raise AssistantAgentError("Please enter a question.")

    ensure_not_cancelled(request_id)
    project, meeting = _run_context(project_id, meeting_id, user_id)
    ensure_not_cancelled(request_id)
    precheck = precheck_message(question)
    if precheck.blocked_reason:
        blocked_result = {
            "answer": precheck.blocked_reason,
            "citations": [],
            "sources": [],
            "tool_calls": [],
            "proposal_ids": [],
            "blocked": True,
            "usage": {
                "requests": 0, "input_tokens": 0, "output_tokens": 0,
                "total_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0,
            },
        }
        blocked_result["workflow"] = runtime_workflow_trace(blocked_result)
        return blocked_result

    from app import settings

    snapshot = settings.snapshot()
    model = _load_model(snapshot)
    model_settings = _model_settings(snapshot)
    intent = classify_intent(question)
    tool_policy = build_tool_policy(intent, question)
    skill = skill_for_intent(intent)
    plan = build_plan(intent, skill, question)
    working_memory = WorkingMemory.from_intent(intent, skill_name=skill.name)
    deps = ProjectAgentDeps(
        user_id=user_id,
        project_id=project.id,
        meeting_id=meeting_id,
        conversation_id=conversation_id,
        request_id=request_id,
        allow_memory_write=precheck.allow_memory_write,
        allow_memory_delete=precheck.allow_memory_delete,
        intent=intent,
        skill_name=skill.name,
        tool_policy=tool_policy,
        working_memory=working_memory,
        plan=plan,
        evidence_search_limit=evidence_search_limit(skill.name, question),
        preferred_meeting_source=_preferred_meeting_source(question, project),
    )
    tool_map = {tool.__name__: tool for tool in READ_TOOLS}
    mcp_registry = McpServerRegistry([build_project_context_manifest()])
    mcp_manifest = mcp_registry.discover("meetflow.project_context")
    for tool_name in tool_policy.allowed_tools:
        if tool_name in mcp_manifest.tool_names:
            mcp_registry.authorize("meetflow.project_context", tool_name, tool_policy)
    selected_tools = [
        tool_map[name]
        for name in tool_policy.allowed_tools
        if name in tool_map
    ]
    previous_summary = conversation_summary(conversation_id)
    memory_capabilities = (
        build_memory_capabilities(
            current_app.config["DATA_DIR"],
            allow_read=memory_read_needed(question),
        )
        if memory_requested(question)
        else []
    )
    agent = Agent(
        model,
        deps_type=ProjectAgentDeps,
        output_type=AssistantAnswer,
        instructions=build_instructions(
            project,
            meeting,
            skill_name=skill.name,
            question=question,
            plan=plan,
            conversation_summary=previous_summary,
        ),
        tools=selected_tools,
        capabilities=memory_capabilities,
        model_settings=model_settings,
        max_tool_concurrency=1,
        retries=1,
        name="Project Assistant",
    )
    history = _build_message_history(conversation_id)
    timeout = model_settings["timeout"]
    try:
        result = agent.run_sync(
            question,
            deps=deps,
            message_history=history or None,
            usage_limits=UsageLimits(
                # A proposal may need an evidence call, a proposal call and one
                # or two structured-output retries. Tool calls remain bounded by
                # the plan; this budget only prevents premature truncation.
                request_limit=6,
                tool_calls_limit=plan.max_tool_calls,
            ),
            timeout=timeout,
        )
    except RequestCancelled:
        raise
    except Exception as exc:
        raise AssistantAgentError(f"The assistant model failed: {exc}") from exc
    ensure_not_cancelled(request_id)

    output = result.output
    if not isinstance(output, AssistantAnswer):
        raise AssistantAgentError("The assistant returned an unsupported response.")
    answer = (output.answer or "").strip()
    if not answer:
        raise AssistantAgentError("The assistant returned an empty answer.")

    citations = _answer_citation_indexes(answer, _citation_values(output.citations))
    citations = [
        number for number in dict.fromkeys(citations)
        if deps.sources.by_index(number) is not None
    ]
    answer, citations = prune_answer_citations(answer, citations, deps.sources.all())

    sources = deps.sources.cited(citations) if citations else deps.sources.all()
    for source in sources:
        source["url"] = build_source_url(source)
    working_memory.add_evidence_refs([
        str(source.get("ref")) for source in sources if source.get("ref")
    ])
    claim_checks = verify_claim_citations(answer, citations, sources)
    ensure_not_cancelled(request_id)
    result_payload = {
        "answer": answer,
        "citations": citations,
        "sources": sources,
        "tool_calls": _tool_trace(result),
        "proposal_ids": list(deps.proposal_ids),
        "claim_checks": [asdict(check) for check in claim_checks],
        "evidence_warnings": [
            check.reason for check in claim_checks
            if check.status != "supported"
        ],
        "working_memory": {
            "skill_name": working_memory.skill_name,
            "evidence_refs": list(working_memory.evidence_refs),
            "persistent": working_memory.persistent,
        },
        "plan": {
            "plan_id": plan.plan_id,
            "goal": plan.goal,
            "steps": [step.model_dump() for step in plan.steps],
            "max_tool_calls": plan.max_tool_calls,
            "requires_approval": plan.requires_approval,
            "status": plan.status.value,
        },
        "intent": intent.model_dump(),
        "skill": {
            "name": skill.name,
            "version": skill.version,
            "max_tool_calls": skill.max_tool_calls,
        },
        "mcp": {
            "server": mcp_manifest.server_name,
            "transport": mcp_manifest.transport,
            "capabilities": list(mcp_manifest.tool_names),
        },
        "blocked": False,
        "usage": _usage_dict(result.usage),
    }
    result_payload["workflow"] = runtime_workflow_trace(result_payload)
    return result_payload
