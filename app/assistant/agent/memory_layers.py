"""Explicit short-term working memory for one Agent run."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.assistant.agent.intent_schema import Intent


class WorkingMemory(BaseModel):
    """Ephemeral state; this object is never written to the long-term store."""

    persistent: bool = False
    intent: Intent
    skill_name: str
    conversation_summary: str = ""
    evidence_refs: list[str] = Field(default_factory=list)
    pending_proposal_ids: list[int] = Field(default_factory=list)
    unresolved_slots: list[str] = Field(default_factory=list)

    @classmethod
    def from_intent(cls, intent: Intent, *, skill_name: str) -> "WorkingMemory":
        return cls(
            intent=intent,
            skill_name=skill_name,
            unresolved_slots=list(intent.required_slots),
        )

    def add_evidence_refs(self, refs: list[str]) -> None:
        for ref in refs:
            if ref and ref not in self.evidence_refs:
                self.evidence_refs.append(ref)


__all__ = ["WorkingMemory"]
