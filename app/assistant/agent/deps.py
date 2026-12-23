"""Run-scoped dependencies passed to every PydanticAI tool."""

from __future__ import annotations

from dataclasses import dataclass, field

from app.assistant.agent.sources import SourceRegistry


@dataclass
class ProjectAgentDeps:
    user_id: int
    project_id: int
    conversation_id: int
    request_id: str
    meeting_id: int | None = None
    sources: SourceRegistry = field(default_factory=SourceRegistry)
    proposal_ids: list[int] = field(default_factory=list)
    allow_memory_write: bool = False
    allow_memory_delete: bool = False
