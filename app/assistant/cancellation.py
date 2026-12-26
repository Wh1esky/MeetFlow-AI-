"""Cooperative cancellation registry for in-flight Assistant requests.

The current Flask/PydanticAI execution path is synchronous. Cancellation is
therefore cooperative: the signal is checked at tool/node boundaries rather
than killing a thread mid-call. This keeps requests safe while still allowing
long graph/tool runs to stop promptly.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field


class RequestCancelled(RuntimeError):
    """Raised when the user cancels an Assistant request."""


@dataclass
class _Control:
    user_id: int
    event: threading.Event = field(default_factory=threading.Event)
    created_at: float = field(default_factory=time.monotonic)


_lock = threading.Lock()
_controls: dict[str, _Control] = {}


def arm_request(request_id: str, user_id: int) -> None:
    if not request_id:
        return
    with _lock:
        _controls[request_id] = _Control(user_id=user_id)


def release_request(request_id: str) -> None:
    if not request_id:
        return
    with _lock:
        _controls.pop(request_id, None)


def request_cancel(request_id: str, user_id: int, *, is_admin: bool = False) -> bool:
    if not request_id:
        return False
    with _lock:
        control = _controls.get(request_id)
        if control is None:
            return False
        if control.user_id != user_id and not is_admin:
            return False
        control.event.set()
        return True


def is_cancelled(request_id: str) -> bool:
    if not request_id:
        return False
    with _lock:
        control = _controls.get(request_id)
        return bool(control and control.event.is_set())


def ensure_not_cancelled(request_id: str) -> None:
    if is_cancelled(request_id):
        raise RequestCancelled("Request cancelled by user.")


def active_request_ids() -> list[str]:
    with _lock:
        return sorted(_controls)


__all__ = [
    "RequestCancelled", "active_request_ids", "arm_request",
    "ensure_not_cancelled", "is_cancelled", "release_request", "request_cancel",
]
