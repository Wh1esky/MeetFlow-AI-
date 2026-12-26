"""Pydantic state and structured outputs for the proposal workflow graph."""
from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field

ProposalKind = Literal["new_task", "task_update", "meeting_link"]
TaskStatus = Literal["pending", "in_progress", "completed", "cancelled"]

PLANNED_NODES = (
    "classify_intent",
    "extract_slots",
    "load_target",
    "retrieve_evidence",
    "validate_evidence",
    "draft_proposal",
    "create_pending_proposal",
    "return_pending",
)


class SlotExtractionOutput(BaseModel):
    """Structured fallback extraction used inside a PydanticAI node."""

    proposal_kind: ProposalKind | None = None
    task_id: int | None = None
    task_title: str | None = None
    title: str | None = None
    owner: str | None = None
    duration_days: int | None = None
    deadline_date: date | None = None
    status: TaskStatus | None = None
    meeting_id: int | None = None
    clarification: str | None = None


class ProposalWorkflowState(BaseModel):
    """Serializable state for one proposal workflow invocation."""

    # Request context.
    user_id: int
    project_id: int
    conversation_id: int | None = None
    meeting_id: int | None = None
    request_id: str = ""
    question: str

    # Deterministic routing metadata.
    intent: dict[str, Any] = Field(default_factory=dict)
    skill_name: str = ""
    target_kind: Literal["task", "meeting"] | None = None
    proposal_kind: ProposalKind | None = None

    # Extracted slots and validation state.
    slots: dict[str, Any] = Field(default_factory=dict)
    missing_slots: list[str] = Field(default_factory=list)
    clarification_reason: str | None = None
    target_id: int | None = None
    target_title: str | None = None
    target_available: bool | None = None
    changes: dict[str, Any] = Field(default_factory=dict)

    # Evidence and sources.
    evidence_refs: list[str] = Field(default_factory=list)
    sources: list[dict[str, Any]] = Field(default_factory=list)
    evidence_valid: bool | None = None
    evidence_error: str | None = None

    # Draft / persisted proposal.
    proposal_draft: dict[str, Any] | None = None
    proposal_id: int | None = None
    idempotent_replay: bool = False

    # Final result.
    outcome: Literal["pending", "clarify", "rejected", "error"] | None = None
    answer: str = ""
    citations: list[int] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)

    # Auditable workflow trace.
    node_history: list[dict[str, Any]] = Field(default_factory=list)
    usage: dict[str, int] = Field(default_factory=dict)
    retries: int = 0
    error: str | None = None
