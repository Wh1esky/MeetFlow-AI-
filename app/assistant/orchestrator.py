"""Unified Assistant turn entry for the hybrid orchestrator.

Routing is intentionally code-level, not configuration-driven:

* task/meeting proposals run through the LangGraph workflow;
* every other request stays on the PydanticAI runtime.

The workflow owns proposal flow control and creates pending proposals
deterministically. PydanticAI remains the model/tool runtime for ordinary
questions and is used only for structured slot extraction inside the graph.
"""
from __future__ import annotations

from typing import Any


def run_assistant_agent(
    *,
    project_id: int,
    meeting_id: int | None,
    conversation_id: int,
    user_id: int,
    question: str,
    request_id: str = "",
) -> dict[str, Any]:
    """Run one Assistant turn through the hybrid orchestration path."""
    from app.assistant.cancellation import (
        arm_request, ensure_not_cancelled, release_request,
    )
    from app.assistant.capacity import assistant_capacity_slot
    from app.assistant.agent.runtime import run_pydantic_agent
    from app.assistant.workflow.runner import (
        is_high_risk_proposal,
        run_proposal_workflow,
    )

    arm_request(request_id, user_id)
    try:
        ensure_not_cancelled(request_id)
        with assistant_capacity_slot():
            ensure_not_cancelled(request_id)
            if is_high_risk_proposal(question):
                result = run_proposal_workflow(
                    project_id=project_id,
                    meeting_id=meeting_id,
                    conversation_id=conversation_id,
                    user_id=user_id,
                    question=question,
                    request_id=request_id,
                )
            else:
                result = run_pydantic_agent(
                    project_id=project_id,
                    meeting_id=meeting_id,
                    conversation_id=conversation_id,
                    user_id=user_id,
                    question=question,
                    request_id=request_id,
                )
            ensure_not_cancelled(request_id)
            return result
    finally:
        release_request(request_id)
