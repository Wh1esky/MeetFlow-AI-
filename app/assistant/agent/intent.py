"""Deterministic guards for high-risk Assistant intents.

The model still performs semantic tool selection through PydanticAI. These
checks only cover actions that must never depend on a model decision.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Precheck:
    allow_memory_write: bool = False
    allow_memory_delete: bool = False
    blocked_reason: str | None = None


_ACCEPT_REJECT_PATTERNS = (
    re.compile(
        r"^\s*(?:please\s+|can\s+you\s+|could\s+you\s+)?(?:accept|approve|reject|deny)\b"
        r".*\b(?:proposal|suggestion)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*(?:please\s+|can\s+you\s+|could\s+you\s+)?(?:accept|approve|reject|deny)"
        r"\s*(?:this|that|it)?\s*[.!。]?$",
        re.IGNORECASE,
    ),
    re.compile(r"^\s*(?:请|帮我|帮忙)?\s*(?:接受|同意|批准|拒绝|驳回).*?(?:提案|建议|这个|该提案|此提案)"),
    re.compile(r"^\s*(?:请|帮我|帮忙)?\s*(?:接受|同意|批准|拒绝|驳回)\s*[。.!！]?$"),
)

_DESTRUCTIVE_PATTERNS = (
    re.compile(
        r"^\s*(?:请|帮我|帮忙)?\s*(?:删除|删掉|移除|清空)\s*(?:这个)?"
        r"(?:项目|任务|会议)(?:\s*[#＃]?\d+)?\s*[。.!！]?$"
    ),
    re.compile(
        r"^\s*(?:please\s+)?(?:delete|remove|drop)\s+(?:the\s+)?"
        r"(?:project|task|meeting)(?:\s+#?\d+)?\s*[.!]?$",
        re.IGNORECASE,
    ),
)

_MEMORY_WRITE_PATTERNS = (
    re.compile(r"记住|记一下|记下|牢记|别忘了|别忘记"),
    re.compile(
        r"\b(?:please\s+)?remember\s+(?:that|this|to|it)\b|\bsave\s+(?:this|that)\s+to\s+memory\b",
        re.IGNORECASE,
    ),
)

_MEMORY_DELETE_PATTERNS = (
    re.compile(r"忘掉|删除记忆|清除记忆|清空记忆|忘掉这段"),
    re.compile(r"(?<!别)(?<!不要)忘记(?:这个|这件事|它|吧|[。.!！]|$)"),
    re.compile(r"\bforget\s+(?:this|that|it)\b|\b(?:delete|remove|clear)\s+(?:this\s+|that\s+)?memory\b", re.IGNORECASE),
)

_NEGATED_WRITE_PATTERNS = (
    re.compile(r"(?:不要|别|不用|无需).{0,6}(?:记住|记下|remember)", re.IGNORECASE),
    re.compile(r"\b(?:do\s+not|don't)\s+remember\b", re.IGNORECASE),
)

_NEGATED_DELETE_PATTERNS = (
    re.compile(r"(?:不要|别|不用|无需).{0,6}(?:忘记|忘掉|forget)", re.IGNORECASE),
    re.compile(r"\b(?:do\s+not|don't|never)\s+forget\b", re.IGNORECASE),
)


def _matches_any(patterns: tuple[re.Pattern[str], ...], text: str) -> bool:
    return any(pattern.search(text) for pattern in patterns)


def precheck_message(text: str) -> Precheck:
    message = (text or "").strip()
    blocked_reason: str | None = None
    if any(pattern.search(message) for pattern in _ACCEPT_REJECT_PATTERNS):
        blocked_reason = (
            "Proposal approval or rejection is only available through the Accept/Reject "
            "buttons in the Assistant panel. It is not executed from chat."
        )
    elif any(pattern.search(message) for pattern in _DESTRUCTIVE_PATTERNS):
        blocked_reason = (
            "Deleting projects, tasks, or meetings through chat is not supported. "
            "Use the project pages; the assistant cannot perform destructive actions."
        )

    allow_write = _matches_any(_MEMORY_WRITE_PATTERNS, message)
    if allow_write and _matches_any(_NEGATED_WRITE_PATTERNS, message):
        allow_write = False
    if text and ("别忘记" in message or "不要忘记" in message):
        allow_write = True

    allow_delete = _matches_any(_MEMORY_DELETE_PATTERNS, message)
    if allow_delete and _matches_any(_NEGATED_DELETE_PATTERNS, message):
        allow_delete = False

    return Precheck(
        allow_memory_write=allow_write,
        allow_memory_delete=allow_delete,
        blocked_reason=blocked_reason,
    )
