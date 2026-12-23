"""MCP-ready capability boundary without coupling the domain to a transport SDK.

The registry models MCP's server/tool/resource boundary. A future stdio or HTTP
adapter can translate these manifests to the official MCP SDK without exposing
the database or bypassing the existing Policy/Approval layers.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from app.assistant.agent.policy import ToolPolicy


class McpCapability(BaseModel):
    name: str
    kind: Literal["tool", "resource", "prompt"]
    read_only: bool = True
    requires_approval: bool = False


class McpServerManifest(BaseModel):
    server_name: str
    version: str = "1.0"
    transport: Literal["local-adapter", "stdio", "streamable-http"] = "local-adapter"
    capabilities: tuple[McpCapability, ...]

    @property
    def tool_names(self) -> tuple[str, ...]:
        return tuple(item.name for item in self.capabilities if item.kind == "tool")

    @property
    def resource_uris(self) -> tuple[str, ...]:
        return tuple(item.name for item in self.capabilities if item.kind == "resource")


def build_project_context_manifest() -> McpServerManifest:
    return McpServerManifest(
        server_name="meetflow.project_context",
        capabilities=(
            McpCapability(name="search_project_knowledge", kind="tool"),
            McpCapability(name="get_project_summary", kind="tool"),
            McpCapability(name="list_tasks", kind="tool"),
            McpCapability(name="get_task", kind="tool"),
            McpCapability(name="get_schedule", kind="tool"),
            McpCapability(name="dry_run_schedule", kind="tool"),
            McpCapability(name="get_meeting", kind="tool"),
            McpCapability(name="list_meetings", kind="tool"),
            McpCapability(name="search_transcript", kind="tool"),
            McpCapability(name="list_project_files", kind="tool"),
            McpCapability(name="get_project_file", kind="tool"),
            McpCapability(name="list_change_sets", kind="tool"),
            McpCapability(name="list_candidates", kind="tool"),
            McpCapability(name="propose_new_task", kind="tool", read_only=False, requires_approval=True),
            McpCapability(name="propose_task_update", kind="tool", read_only=False, requires_approval=True),
            McpCapability(name="propose_meeting_link", kind="tool", read_only=False, requires_approval=True),
            McpCapability(name="project://{project_id}/summary", kind="resource"),
            McpCapability(name="project://{project_id}/evidence/{source_id}", kind="resource"),
        ),
    )


class McpServerRegistry:
    def __init__(self, manifests: list[McpServerManifest] | tuple[McpServerManifest, ...]):
        self._manifests = {manifest.server_name: manifest for manifest in manifests}

    def discover(self, server_name: str) -> McpServerManifest:
        manifest = self._manifests.get(server_name)
        if manifest is None:
            raise PermissionError(f"MCP server is not allowlisted: {server_name}")
        return manifest

    def authorize(self, server_name: str, capability_name: str, policy: ToolPolicy) -> bool:
        manifest = self.discover(server_name)
        capability = next(
            (item for item in manifest.capabilities if item.name == capability_name and item.kind == "tool"),
            None,
        )
        if capability is None:
            raise PermissionError(f"MCP capability is not registered: {capability_name}")
        if capability_name in policy.forbidden_tools:
            raise PermissionError(f"MCP capability is forbidden: {capability_name}")
        if capability_name not in policy.allowed_tools:
            raise PermissionError(f"MCP capability is outside the current tool policy: {capability_name}")
        if not capability.read_only and not policy.requires_approval:
            raise PermissionError(f"MCP write capability requires approval: {capability_name}")
        return True
