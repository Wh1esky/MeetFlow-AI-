"""Bounded, auditable plans for multi-step Agent work."""

from __future__ import annotations

import re
from enum import Enum

from pydantic import BaseModel, Field

from app.assistant.agent.intent_schema import Intent
from app.assistant.agent.skills import SkillManifest


class PlanStatus(str, Enum):
    READY = "ready"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class PlanStep(BaseModel):
    step_id: str
    goal: str
    tool: str
    depends_on: list[str] = Field(default_factory=list)
    expected_evidence: list[str] = Field(default_factory=list)
    max_retries: int = Field(default=1, ge=0, le=2)
    optional: bool = False


class Plan(BaseModel):
    plan_id: str
    goal: str
    intent: Intent
    steps: list[PlanStep]
    allowed_tools: tuple[str, ...]
    max_tool_calls: int = Field(ge=1, le=12)
    requires_approval: bool
    status: PlanStatus = PlanStatus.READY


_EXPLICIT_TASK_RE = re.compile(r"\btask\s*[#:]?\s*\d+\b", re.IGNORECASE)
_WHAT_IF_MARKERS = (
    "what if", "what happens if", "instead of", "takes", "slip", "moves", "move ",
    "假设", "如果", "延期", "改为", "提前",
)


def explicit_task_what_if(question: str) -> bool:
    """True when a schedule what-if names a concrete task id and change."""
    text = question or ""
    return bool(_EXPLICIT_TASK_RE.search(text)) and any(
        marker in text.casefold() for marker in _WHAT_IF_MARKERS
    )


def evidence_search_limit(skill_name: str, question: str) -> int:
    """Allow one evidence search per turn, or three for multi-aspect questions."""
    if skill_name in {"task_proposal", "meeting_proposal"}:
        return 1
    if skill_name in {"knowledge_answer", "meeting_answer", "task_answer"}:
        text = f" {(question or '').casefold()} "
        if any(marker in text for marker in (" and ", "；", ";", "以及", "，", "和")):
            return 3
        return 1
    return 1


def build_plan(intent: Intent, skill: SkillManifest, question: str = "") -> Plan:
    """Build a deterministic minimal plan; it never executes a tool."""
    allowed = tuple(skill.allowed_tools)
    steps: list[PlanStep]
    if intent.action == "simulate":
        if explicit_task_what_if(question):
            steps = [
                PlanStep(
                    step_id="simulation",
                    goal="Run a non-mutating schedule simulation",
                    tool="dry_run_schedule",
                ),
            ]
        else:
            steps = [
                PlanStep(step_id="schedule", goal="Read the deterministic schedule", tool="get_schedule"),
                PlanStep(
                    step_id="simulation", goal="Run a non-mutating schedule simulation", tool="dry_run_schedule",
                    depends_on=["schedule"],
                ),
            ]
    else:
        tool = allowed[0]
        steps = [PlanStep(step_id="answer", goal="Collect evidence for the answer", tool=tool)]

    steps = [step for step in steps if step.tool in allowed]
    if not steps:
        steps = [PlanStep(step_id="answer", goal="Collect project evidence", tool=allowed[0])]
    return Plan(
        plan_id=f"plan:{intent.domain}:{intent.action}",
        goal=f"{intent.domain}.{intent.action}",
        intent=intent,
        steps=steps,
        allowed_tools=allowed,
        max_tool_calls=min(skill.max_tool_calls, 4),
        requires_approval=bool(intent.needs_approval or skill.requires_approval),
    )
