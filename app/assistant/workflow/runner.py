"""Routing and result conversion for the hybrid assistant orchestrator."""
from __future__ import annotations

import logging
import time
from typing import Any

from app.assistant.agent.intent import precheck_message
from app.assistant.cancellation import RequestCancelled
from app.assistant.agent.intent_schema import classify_intent
from app.assistant.agent.skills import skill_for_intent
from app.assistant.agent.sources import build_source_url
from app.assistant.workflow.graph import PROPOSAL_GRAPH
from app.assistant.workflow.state import (
    PLANNED_NODES,
    ProposalWorkflowState,
)

LOGGER = logging.getLogger(__name__)

WORKFLOW_VERSION = "proposal-graph-v1"
_ZERO_USAGE = {
    "requests": 0,
    "input_tokens": 0,
    "output_tokens": 0,
    "total_tokens": 0,
    "cache_read_tokens": 0,
    "cache_write_tokens": 0,
}
_PLAN_GOALS = {
    "classify_intent": "Classify the request deterministically.",
    "extract_slots": "Extract proposal slots and required fields.",
    "load_target": "Validate the target task or meeting.",
    "retrieve_evidence": "Reuse or collect bounded evidence.",
    "validate_evidence": "Validate evidence and proposal fields.",
    "draft_proposal": "Build a structured proposal draft.",
    "create_pending_proposal": "Create one pending proposal idempotently.",
    "return_pending": "Return the pending proposal to the user.",
}


def is_high_risk_proposal(question: str) -> bool:
    text = (question or "").strip()
    if not text or precheck_message(text).blocked_reason:
        return False
    intent = classify_intent(text)
    return intent.action == "propose" and intent.domain in {"task", "meeting"}


def _plan_payload(intent, final: ProposalWorkflowState) -> dict[str, Any]:
    return {
        "plan_id": f"graph:{intent.domain}:{intent.action}",
        "goal": f"{intent.domain}.{intent.action}",
        "steps": [
            {
                "step_id": node,
                "goal": _PLAN_GOALS.get(node, node),
                "tool": node,
                "depends_on": [],
                "expected_evidence": [],
                "max_retries": 1,
            }
            for node in PLANNED_NODES
        ],
        "allowed_tools": [
            "get_meeting_candidate",
            "search_project_knowledge",
        ],
        "write_tools_exposed_to_model": [],
        "max_tool_calls": 4,
        "requires_approval": True,
        "status": "completed" if final.outcome in {"pending", "clarify", "error"} else "failed",
    }


def run_proposal_workflow(
    *,
    project_id: int,
    meeting_id: int | None,
    conversation_id: int,
    user_id: int,
    question: str,
    request_id: str = "",
) -> dict[str, Any]:
    from app.assistant.agent.runtime import AssistantAgentError, _run_context

    text = (question or "").strip()
    if not text:
        raise AssistantAgentError("Please enter a question.")
    # Reuse the existing project/user/meeting access checks before touching the graph.
    _run_context(project_id, meeting_id, user_id)
    intent = classify_intent(text)
    skill = skill_for_intent(intent)
    initial = ProposalWorkflowState(
        user_id=user_id,
        project_id=project_id,
        conversation_id=conversation_id,
        meeting_id=meeting_id,
        request_id=request_id,
        question=text,
    )
    started = time.perf_counter()
    try:
        raw = PROPOSAL_GRAPH.invoke(initial)
    except RequestCancelled:
        raise
    except Exception as exc:
        raise AssistantAgentError(f"Proposal workflow failed: {exc}") from exc
    final = (
        raw if isinstance(raw, ProposalWorkflowState)
        else ProposalWorkflowState.model_validate(raw)
    )
    LOGGER.info(
        "assistant workflow completed: outcome=%s graph=proposal_preapproval "
        "nodes=%s retries=%s idempotent=%s project=%s conversation=%s duration_ms=%.1f",
        final.outcome,
        [event.get("node") for event in final.node_history if isinstance(event, dict)],
        final.retries,
        final.idempotent_replay,
        project_id,
        conversation_id,
        round((time.perf_counter() - started) * 1000, 1),
    )
    usage = {key: int(final.usage.get(key, 0) or 0) for key in _ZERO_USAGE}
    sources = []
    for source in final.sources:
        if not isinstance(source, dict):
            continue
        item = dict(source)
        item["url"] = build_source_url(item)
        sources.append(item)
    plan = _plan_payload(intent, final)
    actual_nodes = [
        event.get("node") for event in final.node_history
        if isinstance(event, dict) and event.get("node")
    ]
    workflow = {
        "version": WORKFLOW_VERSION,
        "mode": "langgraph",
        "graph": "proposal_preapproval",
        "planned_nodes": list(PLANNED_NODES),
        "actual_nodes": actual_nodes,
        "outcome": final.outcome,
        "retries": final.retries,
        "idempotent_replay": final.idempotent_replay,
        "node_history": final.node_history,
    }
    return {
        "answer": final.answer,
        "citations": list(final.citations),
        "sources": sources,
        "tool_calls": list(final.tool_calls),
        "proposal_ids": [final.proposal_id] if final.proposal_id is not None else [],
        "intent": final.intent,
        "skill": {
            "name": final.skill_name or skill.name,
            "version": skill.version,
            "max_tool_calls": skill.max_tool_calls,
        },
        "plan": plan,
        "working_memory": {
            "skill_name": final.skill_name or skill.name,
            "evidence_refs": list(final.evidence_refs),
            "persistent": False,
        },
        "workflow": workflow,
        "blocked": False,
        "usage": usage,
        "mode": "hybrid",
        "error": final.error,
    }
