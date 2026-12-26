"""Run-scoped dependencies passed to every PydanticAI tool."""

from __future__ import annotations

from dataclasses import dataclass, field

from app.assistant.agent.sources import SourceRegistry
from app.assistant.agent.intent_schema import Intent
from app.assistant.agent.policy import ToolPolicy
from app.assistant.agent.memory_layers import WorkingMemory
from app.assistant.agent.planning import Plan


@dataclass
class ProjectAgentDeps:
    user_id: int
    project_id: int
    conversation_id: int
    request_id: str
    meeting_id: int | None = None
    sources: SourceRegistry = field(default_factory=SourceRegistry)
    proposal_ids: list[int] = field(default_factory=list)
    tool_call_counts: dict[str, int] = field(default_factory=dict)
    allow_memory_write: bool = False
    allow_memory_delete: bool = False
    intent: Intent | None = None
    skill_name: str = ""
    tool_policy: ToolPolicy | None = None
    working_memory: WorkingMemory | None = None
    plan: Plan | None = None
    evidence_search_limit: int | None = None
    preferred_meeting_source: str | None = None
