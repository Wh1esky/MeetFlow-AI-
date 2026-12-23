"""Small, versioned business capabilities selected after intent classification."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.assistant.agent.intent_schema import Intent


class SkillManifest(BaseModel):
    name: str
    version: str = "1.0"
    description: str
    domains: tuple[str, ...]
    actions: tuple[str, ...]
    allowed_tools: tuple[str, ...]
    max_tool_calls: int = Field(default=4, ge=1, le=12)
    requires_approval: bool = False


SKILLS: tuple[SkillManifest, ...] = (
    SkillManifest(
        name="project_status", description="Summarize project status", domains=("project",),
        actions=("summarize",), allowed_tools=("get_project_summary",), max_tool_calls=1,
    ),
    SkillManifest(
        name="knowledge_answer", description="Answer with project evidence", domains=("knowledge", "meeting"),
        actions=("answer",), allowed_tools=("search_project_knowledge",), max_tool_calls=2,
    ),
    SkillManifest(
        name="schedule_simulation", description="Run a deterministic schedule what-if", domains=("schedule",),
        actions=("simulate",), allowed_tools=("get_schedule", "dry_run_schedule"), max_tool_calls=2,
    ),
    SkillManifest(
        name="task_proposal", description="Create a pending task proposal", domains=("task",),
        actions=("propose",),
        allowed_tools=("search_project_knowledge", "get_task", "propose_new_task", "propose_task_update"),
        max_tool_calls=4, requires_approval=True,
    ),
    SkillManifest(
        name="meeting_proposal", description="Create a pending meeting link proposal", domains=("meeting",),
        actions=("propose",),
        allowed_tools=("search_project_knowledge", "get_meeting", "propose_meeting_link"),
        max_tool_calls=4, requires_approval=True,
    ),
)


def skill_for_intent(intent: Intent) -> SkillManifest:
    for skill in SKILLS:
        if intent.domain in skill.domains and intent.action in skill.actions:
            return skill
    return SkillManifest(
        name="knowledge_answer", description="Fallback evidence answer", domains=("knowledge",),
        actions=("answer",), allowed_tools=("search_project_knowledge",), max_tool_calls=2,
    )
