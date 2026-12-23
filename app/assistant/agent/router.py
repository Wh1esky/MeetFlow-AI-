"""Deterministic routing for the Project Assistant tool surface."""

from __future__ import annotations

from app.assistant.agent.intent_schema import classify_intent
from app.assistant.agent.policy import build_tool_policy


def route_tool_names(question: str) -> tuple[str, ...]:
    """Return the smallest safe tool surface for a user question.

    This is deliberately conservative. The model can still ask for clarification,
    but it cannot spend calls on unrelated tools for a narrow fact question.
    """
    intent = classify_intent(question)
    return build_tool_policy(intent).allowed_tools
