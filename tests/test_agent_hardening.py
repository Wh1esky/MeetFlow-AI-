import asyncio
import json
from datetime import date

import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel
from sqlalchemy.exc import IntegrityError

from eval.llm_judge_review import build_case_prompt, cohen_kappa
from eval.agent_eval import _workflow_summary
from eval.judging import Judge
from app import settings
from app.action_center import Project
from app.assistant.agent.context import (
    RECENT_MESSAGE_LIMIT,
    maybe_update_conversation_summary,
)
from app.assistant.agent.instructions import build_instructions
from app.assistant.agent.memory import (
    list_memory_files, memory_file_path, memory_main_path,
)
from app.assistant.agent.memory_extraction import (
    memory_candidate_requested, maybe_extract_memory_candidates,
)
from app.assistant.agent.trace import runtime_workflow_trace
from app.assistant.agent.retry import call_with_retry, is_retryable_result
from app.assistant.cancellation import (
    RequestCancelled, arm_request, ensure_not_cancelled, is_cancelled,
    release_request, request_cancel,
)
from app.assistant.capacity import AssistantCapacityError, assistant_capacity_slot
from app.assistant.background import schedule_memory_extraction
from app.assistant.mcp_server import ProjectContextMcpServer
from app.assistant.models import (
    AssistantConversation, AssistantMessage, AssistantProposal,
)
from app.assistant.proposals import apply_proposal
from app.assistant.proposals import proposal_fingerprint
from app.assistant.workflow import nodes as workflow_nodes
from app.assistant.workflow.runner import run_proposal_workflow
from app.assistant.workflow.state import ProposalWorkflowState
from app.extensions import db


def _project(admin, name="Hardening project"):
    project = Project(
        user_id=admin.id,
        name=name,
        start_date=date(2026, 12, 21),
        working_days="1,2,3,4,5",
    )
    db.session.add(project)
    db.session.commit()
    return project


def _conversation(admin, project):
    conversation = AssistantConversation(
        user_id=admin.id, project_id=project.id, title="hardening test",
    )
    db.session.add(conversation)
    db.session.commit()
    return conversation


def _messages(conversation, count=16):
    rows = []
    for index in range(count):
        row = AssistantMessage(
            conversation_id=conversation.id,
            role="user" if index % 2 == 0 else "assistant",
            content=f"message {index}",
        )
        db.session.add(row)
        rows.append(row)
    db.session.commit()
    return rows


def test_rolling_summary_folds_old_messages_and_injects_into_instructions(app, admin):
    project = _project(admin)
    conversation = _conversation(admin, project)
    messages = _messages(conversation, 16)
    calls = []

    def summarizer(existing, older):
        calls.append((existing, [message.id for message in older]))
        return "Earlier decisions and preferences."

    assert maybe_update_conversation_summary(
        conversation.id, summarizer=summarizer,
    )
    db.session.refresh(conversation)
    assert conversation.summary == "Earlier decisions and preferences."
    assert conversation.summarized_until_message_id == messages[5].id
    assert len(calls) == 1
    assert len(calls[0][1]) == 6
    assert not maybe_update_conversation_summary(
        conversation.id, summarizer=summarizer,
    )
    instructions = build_instructions(
        project, conversation_summary=conversation.summary,
    )
    assert "Rolling summary of earlier conversation turns" in instructions
    assert "Earlier decisions and preferences." in instructions
    assert RECENT_MESSAGE_LIMIT == 10


def test_rolling_summary_falls_back_when_model_fails(app, admin):
    project = _project(admin)
    conversation = _conversation(admin, project)
    _messages(conversation, 16)

    def failing_summarizer(_existing, _older):
        raise RuntimeError("model unavailable")

    assert maybe_update_conversation_summary(
        conversation.id, summarizer=failing_summarizer,
    )
    db.session.refresh(conversation)
    assert "message 0" in conversation.summary
    assert conversation.summarized_until_message_id is not None


def test_tool_retry_is_bounded_and_semantic_errors_are_not_retried():
    calls = []

    def transient():
        calls.append("transient")
        if len(calls) == 1:
            return {"ok": False, "error": "connection timeout"}
        return {"ok": True, "data": {"value": 1}}

    result, attempts = call_with_retry(
        transient, max_attempts=3, sleep=lambda _delay: None, rand=lambda: 0,
    )
    assert result["ok"] is True
    assert attempts == 2

    calls.clear()

    def semantic():
        calls.append("semantic")
        return {"ok": False, "error": "Task not found in this project."}

    result, attempts = call_with_retry(semantic, max_attempts=3)
    assert result["ok"] is False
    assert attempts == 1
    assert not is_retryable_result(result)


def test_optional_evidence_search_failure_degrades_instead_of_failing(
    app, admin, monkeypatch,
):
    project = _project(admin)
    state = ProposalWorkflowState(
        user_id=admin.id,
        project_id=project.id,
        request_id="degrade-test",
        question="Please create a task named 'X' based on project records.",
    )

    def explode(*_args, **_kwargs):
        raise TimeoutError("search service timed out")

    monkeypatch.setattr(
        "app.assistant.agent.tools.search_project_knowledge", explode,
    )
    update = workflow_nodes.retrieve_evidence_node(state)
    event = update["node_history"][-1]
    assert event["node"] == "retrieve_evidence"
    assert event["detail"]["degraded"] is True
    assert "TimeoutError" in event["detail"]["error"]
    assert update.get("error") is None


def test_request_cancellation_is_scoped_and_checked():
    arm_request("req-cancel", 7)
    assert not is_cancelled("req-cancel")
    assert request_cancel("req-cancel", 8) is False
    assert request_cancel("req-cancel", 7) is True
    assert is_cancelled("req-cancel")
    with pytest.raises(RequestCancelled):
        ensure_not_cancelled("req-cancel")
    release_request("req-cancel")
    assert not is_cancelled("req-cancel")


def test_cancel_route_and_graph_response(signed_in, admin, app):
    arm_request("route-cancel", admin.id)
    response = signed_in.post("/assistant/requests/route-cancel/cancel")
    assert response.status_code == 200
    assert response.get_json()["cancelled"] is True
    release_request("route-cancel")

    project = _project(admin)
    arm_request("graph-cancel", admin.id)
    assert request_cancel("graph-cancel", admin.id)
    with pytest.raises(RequestCancelled):
        run_proposal_workflow(
            project_id=project.id,
            meeting_id=None,
            conversation_id=0,
            user_id=admin.id,
            question="Please propose a new task named 'Cancelled task'.",
            request_id="graph-cancel",
        )
    release_request("graph-cancel")


def test_concurrency_slot_returns_busy_after_timeout(app):
    settings.save({
        "assistant_max_concurrency": "1",
        "assistant_queue_timeout_seconds": "0",
    })
    with assistant_capacity_slot():
        with pytest.raises(AssistantCapacityError):
            with assistant_capacity_slot(timeout=0):
                pass
    with assistant_capacity_slot(timeout=0):
        pass


def test_mcp_server_protocol_and_read_only_tools():
    server = ProjectContextMcpServer(
        tool_runner=lambda name, arguments: {
            "ok": True, "data": {"name": name, "arguments": arguments},
        },
    )
    initialized = server.handle({
        "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {},
    })
    assert initialized["result"]["serverInfo"]["name"] == "meetflow-project-assistant"
    listed = server.handle({
        "jsonrpc": "2.0", "id": 2, "method": "tools/list",
    })
    names = {tool["name"] for tool in listed["result"]["tools"]}
    assert "search_project_knowledge" in names
    assert "get_project_summary" in names
    assert "write_memory" not in names
    schema = next(
        tool["inputSchema"] for tool in listed["result"]["tools"]
        if tool["name"] == "search_project_knowledge"
    )
    assert schema["type"] == "object"
    called = server.handle({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {"name": "get_project_summary", "arguments": {}},
    })
    assert called["result"]["isError"] is False
    assert "get_project_summary" in called["result"]["content"][0]["text"]
    assert server.handle({
        "jsonrpc": "2.0", "id": 4, "method": "notifications/initialized",
    }) is None
    unknown = server.handle({
        "jsonrpc": "2.0", "id": 5, "method": "tools/call",
        "params": {"name": "write_memory", "arguments": {}},
    })
    assert unknown["error"]["code"] == -32602


def test_mcp_server_calls_real_read_tool(app, admin):
    project = _project(admin)
    server = ProjectContextMcpServer(
        user_id=admin.id, project_id=project.id, app=app,
    )
    result = server.call_tool("get_project_summary", {})
    assert result["ok"] is True
    assert result["data"]["project"] == project.name


def test_automatic_memory_candidate_requires_signal_and_approval(app, admin):
    assert memory_candidate_requested("I prefer weekly status updates.")
    assert memory_candidate_requested("We decided to use a two-week sprint.")
    assert not memory_candidate_requested("Please remember that I prefer weekly updates.")
    assert not memory_candidate_requested("What is the project status?")

    project = _project(admin)
    conversation = _conversation(admin, project)
    proposals = maybe_extract_memory_candidates(
        conversation.id,
        "I prefer weekly status updates.",
        extractor=lambda _question: ["User prefers weekly status updates."],
    )
    assert len(proposals) == 1
    proposal = proposals[0]
    assert proposal.kind == "memory_write"
    assert proposal.status == "pending"
    assert proposal.payload["content"] == "User prefers weekly status updates."
    assert maybe_extract_memory_candidates(
        conversation.id,
        "I prefer weekly status updates.",
        extractor=lambda _question: ["User prefers weekly status updates."],
    ) == []

    memory_db = memory_file_path(app.config["DATA_DIR"])
    if memory_db.exists():
        memory_db.unlink()
    message, ref = apply_proposal(project, proposal, admin.id)
    assert "Memory saved" in message
    assert ref.startswith("memory:")
    files = asyncio.run(list_memory_files(
        app.config["DATA_DIR"], admin.id, project.id, max_chars=4000,
    ))
    assert any("User prefers weekly status updates." in item["content"] for item in files)
    assert memory_main_path(admin.id, project.id).endswith("/main/MEMORY.md")


def test_agent_judge_prompt_has_fixture_evidence_and_kappa():
    prompt = build_case_prompt("agent", {
        "source_case_id": "tool_project_summary",
        "question": "Give me a project status overview.",
        "expected_answer_facts": ["Atlas Migration"],
        "gold_claims": ["Atlas Migration"],
        "must_not_claim": [],
        "expected_citations": [],
        "model": {"answer": "Atlas Migration has 12 tasks."},
    }, None)
    assert "Evaluation fixture snapshot" in prompt
    assert "Launch plan" in prompt
    assert "Atlas Migration" in prompt

    source_prompt = build_case_prompt("agent", {
        "source_case_id": "tool_search_knowledge_budget",
        "question": "What is the approved budget?",
        "expected_answer_facts": ["480,000"],
        "gold_claims": ["Approved Budget: $480,000"],
        "must_not_claim": [],
        "expected_citations": ["file:project_charter"],
        "model": {"answer": "The approved budget is $480,000."},
    }, None)
    assert "Approved Budget: $480,000" in source_prompt
    assert cohen_kappa([
        ("supported", "supported"), ("qualified", "qualified"),
        ("unsupported", "unsupported"),
    ]) == 1.0
    assert cohen_kappa([("supported", "unsupported")]) == 0.0


def test_background_memory_extraction_only_runs_for_memory_signals(app, monkeypatch):
    called = []
    monkeypatch.setattr(
        "app.assistant.agent.memory_extraction.maybe_extract_memory_candidates",
        lambda conversation_id, question: called.append((conversation_id, question)),
    )
    future = schedule_memory_extraction(app, 99, "I prefer weekly status updates.")
    assert future is not None
    future.result(timeout=5)
    assert called and called[0][0] == 99
    assert schedule_memory_extraction(app, 99, "What is the project status?") is None


def test_proposal_fingerprint_is_stable_and_pending_duplicate_is_rejected(
    app, admin,
):
    assert proposal_fingerprint(
        "new_task", {"title": "X", "owner": "Alice"},
    ) == proposal_fingerprint(
        "new_task", {"owner": "Alice", "title": "X"},
    )
    project = _project(admin)
    conversation = _conversation(admin, project)
    fingerprint = proposal_fingerprint("new_task", {"title": "Concurrent task"})
    first = AssistantProposal(
        conversation_id=conversation.id,
        project_id=project.id,
        kind="new_task",
        fingerprint=fingerprint,
        payload_json=json.dumps({"title": "Concurrent task"}),
        status="pending",
    )
    db.session.add(first)
    db.session.commit()
    second = AssistantProposal(
        conversation_id=conversation.id,
        project_id=project.id,
        kind="new_task",
        fingerprint=fingerprint,
        payload_json=json.dumps({"title": "Concurrent task"}),
        status="pending",
    )
    db.session.add(second)
    with pytest.raises(IntegrityError):
        db.session.commit()
    db.session.rollback()


def test_runtime_workflow_trace_and_eval_filter():
    trace = runtime_workflow_trace({
        "plan": {"steps": [{"step_id": "s1", "tool": "search_project_knowledge"}]},
        "tool_calls": [{"name": "search_project_knowledge", "outcome": "success"}],
        "intent": {"domain": "knowledge"},
        "skill": {"name": "knowledge_answer"},
        "blocked": False,
    })
    assert trace["graph"] == "pydanticai_read_only"
    assert trace["planned_nodes"] == ["search_project_knowledge"]
    assert trace["actual_nodes"] == ["search_project_knowledge"]
    summary = _workflow_summary([{
        "workflows": [
            trace,
            {
                "graph": "proposal_preapproval",
                "outcome": "pending",
                "actual_nodes": ["a"],
                "planned_nodes": ["a"],
                "retries": 0,
                "idempotent_replay": False,
            },
        ],
    }])
    assert summary["runs"] == 1
    assert summary["outcomes"] == {"pending": 1}


def test_runtime_turn_persists_workflow_trace(signed_in, admin, monkeypatch):
    project = _project(admin)

    def respond(_messages, info):
        output = info.output_tools[0]
        return ModelResponse(parts=[
            ToolCallPart(
                output.name,
                {"answer": "The project is on track.", "citations": []},
                tool_call_id="final",
            ),
        ])

    import app.assistant.agent.runtime as runtime
    monkeypatch.setattr(
        runtime,
        "_load_model",
        lambda _snapshot: FunctionModel(respond, model_name="workflow-trace-test"),
    )
    response = signed_in.post(
        "/assistant/ask",
        data={"context": f"project:{project.id}", "question": "What is the project status?"},
    )
    assert response.status_code == 302
    message = (
        AssistantMessage.query
        .filter_by(role="assistant")
        .order_by(AssistantMessage.id.desc())
        .first()
    )
    workflow = message.workflow_data
    assert workflow["graph"] == "pydanticai_read_only"
    assert workflow["outcome"] == "answered"


def test_independent_eval_judge_is_opt_in(monkeypatch):
    monkeypatch.setenv("EVAL_JUDGE_MODEL", "MiniMax-M2.7")
    monkeypatch.setenv("EVAL_JUDGE_BASE_URL", "https://api.minimaxi.com/v1")
    monkeypatch.setenv("EVAL_JUDGE_API_KEY", "test-key")
    monkeypatch.delenv("EVAL_JUDGE_ENABLED", raising=False)
    assert Judge.from_env().mode == "rules_only"
    monkeypatch.setenv("EVAL_JUDGE_ENABLED", "1")
    assert Judge.from_env().mode == "independent"
