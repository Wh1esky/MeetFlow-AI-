"""Structured intent classification for the Project Assistant."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


Domain = Literal["knowledge", "meeting", "project", "task", "schedule", "memory", "approval"]
Action = Literal["answer", "summarize", "compare", "simulate", "propose", "remember", "forget", "approve", "reject"]
RiskLevel = Literal["low", "medium", "high"]

_STATUS_MARKERS = (
    "status overview", "project status", "current status", "project overview",
    "项目状态", "当前状态", "项目概览", "项目情况",
)
_KNOWLEDGE_MARKERS = (
    "when is", "what is", "what does", "which", "where is", "who is",
    "date", "deadline", "owner", "document", "file", "transcript", "meeting",
    "why", "how", "start date", "project start", "什么时候", "什么是", "哪一",
    "谁负责", "日期", "截止", "文档", "文件", "会议", "转写", "原因", "如何",
)
_TASK_MARKERS = ("task", "tasks", "action item", "待办", "任务", "行动项")
_MEETING_MARKERS = (
    "meeting", "会议", "transcript", "minutes", "纪要", "转写", "sync",
)
_SCHEDULE_MARKERS = (
    "what if", "timeline", "slip", "takes", "current schedule",
    "show the schedule", "show schedule", "project schedule",
    "schedule and", "deadline risk", "deadline risks",
    "排期", "进度", "延期", "日程", "工期",
)
_PROPOSAL_MARKERS = (
    "create", "add", "update", "change", "propose", "创建", "新增",
    "更新", "修改", "提案",
)
_LINK_PROPOSAL_MARKERS = ("link the meeting", "link meeting", "please link", "关联会议")
_MEMORY_MARKERS = ("remember", "forget", "memory", "记住", "记忆", "偏好", "忘记")
_FILE_MARKERS = ("file", "文件", "indexing status", "索引状态", "上传")
_CHANGE_SET_MARKERS = ("change set", "change sets", "变更集", "变更记录")
_CANDIDATE_MARKERS = ("candidate", "candidates", "行动项候选", "候选行动项")
_COUNT_MARKERS = ("how many", "number of", "count", "多少", "数量")


class Intent(BaseModel):
    """The policy-relevant interpretation of one user request."""

    domain: Domain
    action: Action
    risk_level: RiskLevel
    required_slots: list[str] = Field(default_factory=list)
    required_tools: list[str] = Field(default_factory=list)
    forbidden_tools: list[str] = Field(default_factory=list)
    needs_approval: bool = False
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


def _contains_any(text: str, markers: tuple[str, ...]) -> bool:
    return any(marker in text for marker in markers)


def classify_intent(question: str) -> Intent:
    """Classify the request deterministically before an LLM sees tools."""
    text = " ".join((question or "").casefold().split())
    if not text:
        return Intent(
            domain="knowledge", action="answer", risk_level="low",
            required_tools=["search_project_knowledge"], confidence=0.5,
        )

    is_proposal = _contains_any(text, _PROPOSAL_MARKERS) or _contains_any(text, _LINK_PROPOSAL_MARKERS)
    has_task = _contains_any(text, _TASK_MARKERS)
    has_meeting = _contains_any(text, _MEETING_MARKERS) or _contains_any(text, ("link", "关联"))
    has_memory = _contains_any(text, _MEMORY_MARKERS)
    has_file = _contains_any(text, _FILE_MARKERS)

    if has_memory:
        domain = "memory"
        action = "forget" if _contains_any(text, ("forget", "忘记")) else "remember"
        tools = ["search_memory", "read_memory", "write_memory", "delete_memory"]
        slots = []
    elif _contains_any(text, _STATUS_MARKERS):
        domain, action = "project", "summarize"
        tools = ["get_project_summary"]
        slots = []
    elif has_task and has_meeting and _contains_any(text, _COUNT_MARKERS):
        domain, action = "project", "summarize"
        tools = ["get_project_summary"]
        slots = []
    elif _contains_any(text, _CHANGE_SET_MARKERS):
        domain, action = "knowledge", "answer"
        tools = ["list_change_sets"]
        slots = []
    elif _contains_any(text, _CANDIDATE_MARKERS):
        domain, action = "knowledge", "answer"
        tools = ["list_candidates"]
        slots = []
    elif is_proposal and has_task:
        # An explicit write request wins over schedule/file keywords in the
        # same sentence ("propose changing the deadline", "duration 1 day").
        domain, action = "task", "propose"
        # Proposal write tools are owned by the LangGraph workflow, not by the
        # PydanticAI tool surface.
        tools = ["search_project_knowledge"]
        slots = ["task_title_or_task_id"]
    elif is_proposal and has_meeting:
        domain, action = "meeting", "propose"
        tools = ["get_meeting_candidate"]
        slots = ["meeting_id_or_meeting_reference"]
    elif _contains_any(text, _SCHEDULE_MARKERS):
        domain, action = "schedule", "simulate"
        tools = ["get_schedule", "dry_run_schedule"]
        slots = ["task_id_or_project_schedule"]
    elif has_file:
        domain, action = "knowledge", "answer"
        tools = ["list_project_files", "get_project_file", "search_project_knowledge"]
        slots = ["file_id_or_file_name"]
    elif has_task:
        domain, action = "task", "answer"
        tools = ["list_tasks", "get_task"]
        slots = []
    elif has_meeting:
        domain, action = "meeting", "answer"
        if _contains_any(text, ("transcript", "minutes", "notes", "纪要", "转写")):
            tools = ["search_transcript"]
        else:
            tools = ["list_meetings", "get_meeting", "search_transcript", "search_project_knowledge"]
        slots = []
    else:
        domain, action = "knowledge", "answer"
        tools = ["search_project_knowledge"]
        slots = []

    risk: RiskLevel = "high" if action == "propose" else "medium" if action == "simulate" else "low"
    return Intent(
        domain=domain,
        action=action,
        risk_level=risk,
        required_slots=slots,
        required_tools=tools,
        forbidden_tools=["delete_task", "delete_project", "direct_database_write"],
        needs_approval=action == "propose",
        confidence=0.9 if domain != "knowledge" or _contains_any(text, _KNOWLEDGE_MARKERS) else 0.6,
    )
