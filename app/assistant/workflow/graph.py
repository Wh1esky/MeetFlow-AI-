"""Compiled LangGraph topology for the proposal workflow."""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from app.assistant.workflow import nodes
from app.assistant.workflow.state import ProposalWorkflowState


def _cancellable(node):
    def wrapped(state):
        from app.assistant.cancellation import ensure_not_cancelled

        ensure_not_cancelled(getattr(state, "request_id", ""))
        return node(state)

    wrapped.__name__ = getattr(node, "__name__", "workflow_node")
    return wrapped


def build_proposal_graph():
    graph = StateGraph(ProposalWorkflowState)
    graph.add_node("classify_intent", _cancellable(nodes.classify_intent_node))
    graph.add_node("extract_slots", _cancellable(nodes.extract_slots_node))
    graph.add_node("load_target", _cancellable(nodes.load_target_node))
    graph.add_node("retrieve_evidence", _cancellable(nodes.retrieve_evidence_node))
    graph.add_node("validate_evidence", _cancellable(nodes.validate_evidence_node))
    graph.add_node("draft_proposal", _cancellable(nodes.draft_proposal_node))
    graph.add_node(
        "create_pending_proposal", _cancellable(nodes.create_pending_proposal_node),
    )
    graph.add_node("return_pending", _cancellable(nodes.return_pending_node))
    graph.add_node(
        "return_clarification", _cancellable(nodes.return_clarification_node),
    )
    graph.add_node("return_error", _cancellable(nodes.return_error_node))

    graph.add_edge(START, "classify_intent")
    graph.add_conditional_edges(
        "classify_intent",
        nodes.after_classify,
        {"extract_slots": "extract_slots", "return_error": "return_error"},
    )
    graph.add_conditional_edges(
        "extract_slots",
        nodes.after_extract,
        {
            "load_target": "load_target",
            "return_clarification": "return_clarification",
            "return_error": "return_error",
        },
    )
    graph.add_conditional_edges(
        "load_target",
        nodes.after_load,
        {
            "retrieve_evidence": "retrieve_evidence",
            "return_clarification": "return_clarification",
            "return_error": "return_error",
        },
    )
    graph.add_edge("retrieve_evidence", "validate_evidence")
    graph.add_conditional_edges(
        "validate_evidence",
        nodes.after_validate,
        {
            "draft_proposal": "draft_proposal",
            "return_clarification": "return_clarification",
            "return_error": "return_error",
        },
    )
    graph.add_conditional_edges(
        "draft_proposal",
        nodes.after_draft,
        {
            "create_pending_proposal": "create_pending_proposal",
            "return_clarification": "return_clarification",
            "return_error": "return_error",
        },
    )
    graph.add_conditional_edges(
        "create_pending_proposal",
        nodes.after_create,
        {
            "return_pending": "return_pending",
            "return_error": "return_error",
        },
    )
    graph.add_edge("return_pending", END)
    graph.add_edge("return_clarification", END)
    graph.add_edge("return_error", END)
    return graph.compile()


PROPOSAL_GRAPH = build_proposal_graph()
