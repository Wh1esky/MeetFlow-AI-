"""Uniform trace payload for read-only PydanticAI runtime turns."""
from __future__ import annotations

from typing import Any


def runtime_workflow_trace(result: dict[str, Any]) -> dict[str, Any]:
    """Describe a read-only turn using the same top-level shape as graph traces."""
    plan = result.get("plan") or {}
    steps = plan.get("steps") if isinstance(plan, dict) else []
    tool_calls = result.get("tool_calls") or []
    planned_nodes = [
        str(step.get("tool") or step.get("step_id") or "")
        for step in (steps or [])
        if isinstance(step, dict)
    ]
    actual_nodes = [
        str(call.get("name") or "")
        for call in tool_calls
        if isinstance(call, dict) and call.get("name")
    ]
    retries = sum(
        max(0, int(call.get("attempts") or 1) - 1)
        for call in tool_calls
        if isinstance(call, dict)
    )
    blocked = bool(result.get("blocked"))
    return {
        "version": "agent-runtime-v1",
        "graph": "pydanticai_read_only",
        "orchestrator": "hybrid",
        "outcome": "blocked" if blocked else "answered",
        "planned_nodes": [node for node in planned_nodes if node],
        "actual_nodes": actual_nodes,
        "tool_calls": tool_calls,
        "intent": result.get("intent"),
        "skill": result.get("skill"),
        "plan": plan or None,
        "retries": retries,
        "idempotent_replay": False,
        "node_history": [],
    }


__all__ = ["runtime_workflow_trace"]
