"""Deterministic routing for the Project Assistant tool surface."""

from __future__ import annotations

import re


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
_SCHEDULE_MARKERS = ("schedule", "timeline", "slip", "排期", "进度", "延期", "日程")
_PROPOSAL_MARKERS = (
    "create", "add", "update", "change", "link", "propose", "创建", "新增",
    "更新", "修改", "关联", "提案",
)


def _contains_any(text: str, markers: tuple[str, ...]) -> bool:
    return any(marker in text for marker in markers)


def route_tool_names(question: str) -> tuple[str, ...]:
    """Return the smallest safe tool surface for a user question.

    This is deliberately conservative. The model can still ask for clarification,
    but it cannot spend calls on unrelated tools for a narrow fact question.
    """
    text = " ".join((question or "").casefold().split())
    if not text:
        return ("search_project_knowledge",)

    is_proposal = _contains_any(text, _PROPOSAL_MARKERS)
    if _contains_any(text, _STATUS_MARKERS):
        names = ["get_project_summary"]
    elif _contains_any(text, _SCHEDULE_MARKERS):
        names = ["get_schedule", "dry_run_schedule"]
    elif _contains_any(text, _TASK_MARKERS) and not _contains_any(text, _KNOWLEDGE_MARKERS):
        names = ["list_tasks", "get_task"]
    elif _contains_any(text, _KNOWLEDGE_MARKERS):
        names = ["search_project_knowledge"]
    else:
        names = ["search_project_knowledge"]

    if is_proposal:
        if _contains_any(text, _TASK_MARKERS):
            names.extend(["propose_new_task", "propose_task_update"])
        if _contains_any(text, ("meeting", "会议", "link", "关联")):
            names.append("propose_meeting_link")
    return tuple(dict.fromkeys(names))
