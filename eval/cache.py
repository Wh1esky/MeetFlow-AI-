"""File cache for paid real-model evaluation outputs.

Only read-only/stateless generation results are cached. Cache keys include the
model/prompt/fixture/tool/retrieval context so a retrieval or prompt change does
not silently reuse stale model output.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path

from eval.common import RESULTS_DIR

CACHE_SCHEMA_VERSION = "eval-cache-v1"


def cache_dir() -> Path:
    path = Path(os.environ.get("EVAL_CACHE_DIR") or (RESULTS_DIR / "cache"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def is_enabled() -> bool:
    return os.environ.get("EVAL_CACHE_ENABLED", "1").strip().lower() not in {
        "0", "false", "no", "off",
    }


def make_key(payload: dict) -> str:
    canonical = json.dumps(
        {"schema": CACHE_SCHEMA_VERSION, **payload},
        ensure_ascii=False, sort_keys=True, default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load(key: str) -> dict | None:
    path = cache_dir() / f"{key}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def store(key: str, payload: dict) -> None:
    path = cache_dir() / f"{key}.json"
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def tool_schema_hash() -> str:
    """Stable signature of the tools exposed to the assistant."""
    try:
        from app.assistant.agent.instructions import (
            AGENT_PROMPT_VERSION, build_instructions,
        )
        from app.assistant.agent.tools import READ_TOOLS
        from app.assistant.workflow.runner import WORKFLOW_VERSION

        tools = [*READ_TOOLS]
        description = [
            {
                "name": tool.__name__,
                "doc": (tool.__doc__ or "").strip(),
                "signature": str(inspect.signature(tool)),
            }
            for tool in tools
        ]
        memory_tools = ["read_memory", "search_memory", "write_memory", "delete_memory"]
        return hashlib.sha256(json.dumps({
            "prompt_version": AGENT_PROMPT_VERSION,
            "instructions_source": hashlib.sha256(
                inspect.getsource(build_instructions).encode("utf-8")
            ).hexdigest(),
            "tools": description,
            "memory_tools": memory_tools,
            "workflow_version": WORKFLOW_VERSION,
        }, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    except Exception:
        return "unknown"


def runtime_versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    result = {}
    for name in ("pydantic-ai-slim", "pydantic-ai-harness", "openai", "langgraph"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = ""
    return result
