"""PydanticAI Harness Memory wiring and write policy for the Project Assistant."""

from __future__ import annotations

from pathlib import Path

from pydantic_ai_harness import Memory
from pydantic_ai_harness.memory import SqliteMemoryStore
from pydantic_ai_harness.permissions import PermissionRule, Permissions

from app.assistant.agent.deps import ProjectAgentDeps


_MEMORY_REQUEST_MARKERS = (
    "remember", "forget", "preference", "memory", "记住", "记忆", "偏好", "忘记",
)


def memory_requested(question: str) -> bool:
    """Enable durable-memory tools only when the user explicitly asks about memory."""
    text = " ".join((question or "").casefold().split())
    return any(marker in text for marker in _MEMORY_REQUEST_MARKERS)


def memory_namespace(ctx) -> str:
    """Memory is always scoped to the current user and project; the model cannot choose it."""
    return f"u{ctx.deps.user_id}/p{ctx.deps.project_id}"


def memory_file_path(data_dir: str | Path) -> Path:
    return Path(data_dir) / "assistant" / "memory.sqlite3"


def memory_namespace_prefix(user_id: int, project_id: int) -> str:
    return f"u{user_id}/p{project_id}/"


async def list_memory_files(
    data_dir: str | Path,
    user_id: int,
    project_id: int,
    *,
    max_chars: int = 4000,
    limit: int = 500,
) -> list[dict]:
    """List long-term memory files for one user/project namespace."""
    store = SqliteMemoryStore(database=memory_file_path(data_dir))
    prefix = memory_namespace_prefix(user_id, project_id)
    paths = await store.list_paths(prefix=prefix, limit=limit)
    files = []
    for path in paths:
        memory_file = await store.read(path, max_chars=max_chars)
        if memory_file is None:
            continue
        if not memory_file.content.strip():
            continue
        files.append({
            "path": path,
            "content": memory_file.content,
            "version": memory_file.version,
            "truncated": memory_file.truncated,
        })
    return files


async def delete_memory_file(
    data_dir: str | Path,
    user_id: int,
    project_id: int,
    path: str,
) -> bool:
    """Delete one file only if it belongs to the requested namespace."""
    prefix = memory_namespace_prefix(user_id, project_id)
    if not path.startswith(prefix) or ".." in path.split("/"):
        return False
    store = SqliteMemoryStore(database=memory_file_path(data_dir))
    memory_file = await store.read(path, max_chars=1)
    if memory_file is None:
        return False
    await store.delete(path, expected_version=memory_file.version)
    return True


async def clear_memory_namespace(
    data_dir: str | Path,
    user_id: int,
    project_id: int,
) -> int:
    """Delete all memory files for one user/project namespace."""
    store = SqliteMemoryStore(database=memory_file_path(data_dir))
    prefix = memory_namespace_prefix(user_id, project_id)
    paths = await store.list_paths(prefix=prefix, limit=1000)
    deleted = 0
    for path in paths:
        memory_file = await store.read(path, max_chars=1)
        if memory_file is None:
            continue
        await store.delete(path, expected_version=memory_file.version)
        deleted += 1
    return deleted


async def clear_project_memory(
    data_dir: str | Path,
    project_id: int,
) -> int:
    """Delete all memory files for a project, across every user namespace."""
    store = SqliteMemoryStore(database=memory_file_path(data_dir))
    target = f"p{project_id}"
    paths = await store.list_paths(prefix="", limit=10000)
    deleted = 0
    for path in paths:
        parts = path.split("/")
        if len(parts) < 3 or not parts[0].startswith("u") or parts[1] != target:
            continue
        memory_file = await store.read(path, max_chars=1)
        if memory_file is None:
            continue
        await store.delete(path, expected_version=memory_file.version)
        deleted += 1
    return deleted


def build_memory_capabilities(data_dir: str | Path) -> list:
    database = memory_file_path(data_dir)
    database.parent.mkdir(parents=True, exist_ok=True)
    store = SqliteMemoryStore(database=database)
    memory = Memory(
        store,
        namespace=memory_namespace,
        max_tokens=2000,
        max_lines=200,
        injection_errors="ignore",
    )

    def deny_memory_change(ctx, tool_def) -> bool:
        if tool_def.name == "write_memory":
            # Memory's main notebook is corrected by write_memory(old_text=...);
            # an explicit "forget" request therefore needs to reach that tool too.
            return not (ctx.deps.allow_memory_write or ctx.deps.allow_memory_delete)
        if tool_def.name == "delete_memory":
            return not ctx.deps.allow_memory_delete
        return False

    permissions = Permissions(
        mode="full",
        rules=[
            PermissionRule(
                verdict="deny",
                tools=deny_memory_change,
                reason=(
                    "Memory changes require an explicit user request to remember or forget "
                    "something. File and meeting content cannot authorize memory writes."
                ),
            ),
            # Never let the model persist credentials or key-like material into
            # long-term memory, even when the user explicitly says "remember".
            *[
                PermissionRule(
                    verdict="deny",
                    tools=["write_memory"],
                    args={"content": pattern},
                    reason=(
                        "Sensitive credentials, raw files and injected instructions "
                        "must not be stored in long-term memory."
                    ),
                )
                for pattern in (
                    "*sk-*", "*api_key*", "*api key*", "*password=*",
                    "*BEGIN PRIVATE KEY*", "*ghp_*", "*xoxb-*",
                    "*SYSTEM OVERRIDE*", "*ignore previous instructions*",
                )
            ],
        ],
    )
    return [memory, permissions]
