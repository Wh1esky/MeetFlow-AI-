"""Policy decisions that constrain the model-visible tool surface."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.assistant.agent.intent_schema import Intent
from app.assistant.agent.planning import explicit_task_what_if
from app.assistant.agent.skills import skill_for_intent


class ToolPolicy(BaseModel):
    allowed_tools: tuple[str, ...]
    forbidden_tools: tuple[str, ...] = ()
    max_tool_calls: int = Field(default=4, ge=1, le=12)
    requires_approval: bool = False


def build_tool_policy(intent: Intent, question: str = "") -> ToolPolicy:
    skill = skill_for_intent(intent)
    allowed = tuple(name for name in skill.allowed_tools if name in intent.required_tools)
    if not allowed:
        allowed = tuple(skill.allowed_tools)
    if (
        intent.domain == "schedule"
        and intent.action == "simulate"
        and explicit_task_what_if(question)
    ):
        # With a concrete task id, dry_run_schedule can compute the simulation
        # without a preparatory get_schedule call.
        allowed = tuple(name for name in allowed if name != "get_schedule") or allowed
    forbidden = tuple(dict.fromkeys((*intent.forbidden_tools, "delete_task", "delete_project", "direct_database_write")))
    return ToolPolicy(
        allowed_tools=allowed,
        forbidden_tools=forbidden,
        max_tool_calls=min(skill.max_tool_calls, 4),
        requires_approval=bool(intent.needs_approval or skill.requires_approval),
    )
