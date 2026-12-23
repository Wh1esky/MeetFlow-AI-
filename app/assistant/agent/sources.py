"""Per-run source registry used for citations and UI source cards."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from flask import url_for


@dataclass
class SourceRegistry:
    """Assign stable citation numbers to sources returned by tools in one run."""

    items: list[dict[str, Any]] = field(default_factory=list)
    _by_ref: dict[str, dict[str, Any]] = field(default_factory=dict, repr=False)

    def register(self, source: dict[str, Any] | None) -> dict[str, Any] | None:
        if not isinstance(source, dict):
            return None
        ref = str(source.get("ref") or "").strip()
        if not ref:
            return None
        existing = self._by_ref.get(ref)
        if existing is not None:
            return existing
        entry = dict(source)
        entry["ref"] = ref
        entry["index"] = len(self.items) + 1
        self.items.append(entry)
        self._by_ref[ref] = entry
        return entry

    def get(self, ref: str) -> dict[str, Any] | None:
        return self._by_ref.get(str(ref))

    def by_index(self, index: int) -> dict[str, Any] | None:
        if isinstance(index, bool) or not isinstance(index, int):
            return None
        if index < 1 or index > len(self.items):
            return None
        return self.items[index - 1]

    def all(self) -> list[dict[str, Any]]:
        return list(self.items)

    def cited(self, indexes: list[int]) -> list[dict[str, Any]]:
        seen: set[int] = set()
        result: list[dict[str, Any]] = []
        for index in indexes:
            if index in seen:
                continue
            source = self.by_index(index)
            if source is None:
                continue
            seen.add(index)
            result.append(source)
        return result


def build_source_url(source: dict[str, Any]) -> str | None:
    """Build the UI target for a source, if the target type is supported."""
    target = source.get("target") or {}
    if not isinstance(target, dict):
        return None
    kind = target.get("type")
    try:
        if kind == "chunk":
            if target.get("source_type") == "file" and target.get("file_id"):
                anchor = f"#chunk-{target.get('chunk_id')}"
                return url_for("assistant.file_detail", file_id=target["file_id"]) + anchor
            if target.get("meeting_id"):
                anchor = (
                    "#transcript-content"
                    if target.get("source_type") == "meeting_transcript"
                    else "#minutes-content"
                )
                return url_for("meetings.detail", meeting_id=target["meeting_id"]) + anchor
        if kind == "task" and target.get("task_id"):
            return url_for("actions.task_page", task_id=target["task_id"])
        if kind == "meeting" and target.get("meeting_id"):
            return url_for("meetings.detail", meeting_id=target["meeting_id"])
        if kind == "project" and target.get("project_id"):
            return url_for("actions.project", project_id=target["project_id"])
    except Exception:
        return None
    return None
