"""LangGraph proposal workflow package."""

from app.assistant.workflow.runner import (
    is_high_risk_proposal,
    run_proposal_workflow,
)

__all__ = ["is_high_risk_proposal", "run_proposal_workflow"]
