import pytest

from app.assistant.agent.intent_schema import classify_intent
from app.assistant.agent.mcp_boundary import (
    McpServerRegistry,
    build_project_context_manifest,
)
from app.assistant.agent.policy import build_tool_policy


def test_project_context_manifest_exposes_read_tools_and_resources():
    manifest = build_project_context_manifest()

    assert manifest.server_name == "meetflow.project_context"
    assert "search_project_knowledge" in manifest.tool_names
    assert "get_meeting_candidate" in manifest.tool_names
    assert "propose_task_update" not in manifest.tool_names
    assert "propose_new_task" not in manifest.tool_names
    assert all(capability.read_only for capability in manifest.capabilities if capability.kind == "tool")
    assert "project://{project_id}/summary" in manifest.resource_uris
    assert manifest.transport == "local-adapter"


def test_mcp_registry_requires_server_allowlist():
    registry = McpServerRegistry([build_project_context_manifest()])

    assert registry.discover("meetflow.project_context")
    with pytest.raises(PermissionError):
        registry.discover("unknown.server")


def test_mcp_registry_rejects_unregistered_proposal_capability():
    manifest = build_project_context_manifest()
    registry = McpServerRegistry([manifest])
    intent = classify_intent("Create a task to publish the runbook.")
    policy = build_tool_policy(intent)

    with pytest.raises(PermissionError):
        registry.authorize(
            "meetflow.project_context", "propose_new_task", policy,
        )
    with pytest.raises(PermissionError):
        registry.authorize(
            "meetflow.project_context", "delete_task", policy,
        )
