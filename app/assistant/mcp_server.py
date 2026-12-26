"""Minimal read-only MCP server over stdio.

Run with a project/user scope:

    python -m app.assistant.mcp_server --user-id 1 --project-id 1

The server exposes the same read-only project tools used by the Agent. It
never exposes proposal, memory-write, database, or filesystem tools; every
tool call still goes through the existing ProjectAgentDeps permission checks.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import uuid
from types import SimpleNamespace
from typing import Any

from pydantic_ai.tools import Tool

from app.assistant.agent.tools import READ_TOOLS

LOGGER = logging.getLogger("mom.assistant.mcp")

PROTOCOL_VERSION = "2024-11-05"


class ProjectContextMcpServer:
    """JSON-RPC/MCP request handler with an injectable tool runner for tests."""

    def __init__(
        self,
        *,
        user_id: int | None = None,
        project_id: int | None = None,
        app=None,
        tool_runner=None,
    ):
        self.user_id = user_id
        self.project_id = project_id
        self.app = app
        self.tool_runner = tool_runner
        self._tools = {function.__name__: Tool(function) for function in READ_TOOLS}

    def list_tools(self) -> list[dict[str, Any]]:
        tools = []
        for name, tool in self._tools.items():
            schema = tool.function_schema
            tools.append({
                "name": name,
                "description": schema.description or "",
                "inputSchema": schema.json_schema,
                "annotations": {"readOnlyHint": True},
            })
        return tools

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if self.tool_runner is not None:
            return self.tool_runner(name, arguments)
        if name not in self._tools:
            raise ValueError(f"Unknown tool: {name}")
        if self.user_id is None or self.project_id is None:
            raise ValueError("MCP server requires --user-id and --project-id")
        if self.app is None:
            from app import create_app

            self.app = create_app()
        from app.assistant.agent.deps import ProjectAgentDeps

        tool = self._tools[name]
        schema = tool.function_schema
        validated = schema.validator.validate_python(arguments or {})
        with self.app.app_context():
            deps = ProjectAgentDeps(
                user_id=int(self.user_id),
                project_id=int(self.project_id),
                conversation_id=0,
                request_id=f"mcp-{uuid.uuid4().hex[:12]}",
                skill_name="project_context",
            )
            context = SimpleNamespace(deps=deps)
            result = (
                schema.function(context, **validated)
                if schema.takes_ctx
                else schema.function(**validated)
            )
        return result if isinstance(result, dict) else {"ok": True, "data": result}

    def _error(self, request_id, code: int, message: str) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": code, "message": message},
        }

    def handle(self, message: Any) -> dict[str, Any] | None:
        if not isinstance(message, dict):
            return self._error(None, -32600, "Invalid Request")
        request_id = message.get("id")
        method = message.get("method")
        if method is None:
            # A JSON-RPC response from the client; nothing to answer.
            return None
        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {
                        "name": "meetflow-project-assistant",
                        "version": "1.0.0",
                    },
                },
            }
        if method.startswith("notifications/"):
            return None
        if method == "ping":
            return {"jsonrpc": "2.0", "id": request_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": request_id, "result": {"tools": self.list_tools()}}
        if method == "resources/list":
            return {"jsonrpc": "2.0", "id": request_id, "result": {"resources": []}}
        if method == "prompts/list":
            return {"jsonrpc": "2.0", "id": request_id, "result": {"prompts": []}}
        if method == "tools/call":
            params = message.get("params") or {}
            if not isinstance(params, dict):
                return self._error(request_id, -32602, "Invalid params")
            name = str(params.get("name") or "")
            arguments = params.get("arguments") or {}
            if name not in self._tools:
                return self._error(request_id, -32602, f"Unknown tool: {name}")
            if not isinstance(arguments, dict):
                return self._error(request_id, -32602, "Tool arguments must be an object")
            try:
                result = self.call_tool(name, arguments)
            except Exception as exc:  # surfaced to the MCP client as a tool error
                result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {
                    "content": [{
                        "type": "text",
                        "text": json.dumps(result, ensure_ascii=False, default=str),
                    }],
                    "isError": not bool(result.get("ok", True)),
                },
            }
        return self._error(request_id, -32601, f"Method not found: {method}")

    def serve_stdio(self, stdin=None, stdout=None) -> int:
        reader = stdin or sys.stdin
        writer = stdout or sys.stdout
        for line in reader:
            if not line.strip():
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError as exc:
                response = self._error(None, -32700, f"Parse error: {exc}")
            else:
                response = self.handle(message)
            if response is not None:
                writer.write(json.dumps(response, ensure_ascii=False) + "\n")
                writer.flush()
        return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user-id", type=int, default=None)
    parser.add_argument("--project-id", type=int, default=None)
    args = parser.parse_args(argv)
    user_id = args.user_id if args.user_id is not None else os.environ.get("MCP_USER_ID")
    project_id = (
        args.project_id if args.project_id is not None else os.environ.get("MCP_PROJECT_ID")
    )
    if not user_id or not project_id:
        parser.error("--user-id and --project-id are required (or set MCP_USER_ID/MCP_PROJECT_ID)")
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
    server = ProjectContextMcpServer(user_id=int(user_id), project_id=int(project_id))
    return server.serve_stdio()


if __name__ == "__main__":
    raise SystemExit(main())
