"""Process-local concurrency guard for Assistant turns."""
from __future__ import annotations

import threading
from contextlib import contextmanager


class AssistantCapacityError(RuntimeError):
    """Raised when the Assistant has no free concurrency slot."""


_lock = threading.Lock()
_semaphores: dict[int, threading.BoundedSemaphore] = {}


def _settings() -> tuple[int, float]:
    from app import settings

    try:
        snapshot = settings.snapshot()
        limit = max(1, int(snapshot.get("assistant_max_concurrency") or 4))
        timeout = max(0.0, float(snapshot.get("assistant_queue_timeout_seconds") or 5))
    except Exception:  # outside an app context / incomplete setup
        limit, timeout = 4, 5.0
    return limit, timeout


def _semaphore(limit: int) -> threading.BoundedSemaphore:
    with _lock:
        semaphore = _semaphores.get(limit)
        if semaphore is None:
            semaphore = threading.BoundedSemaphore(limit)
            _semaphores[limit] = semaphore
        return semaphore


@contextmanager
def assistant_capacity_slot(timeout: float | None = None):
    limit, configured_timeout = _settings()
    wait = configured_timeout if timeout is None else max(0.0, float(timeout))
    semaphore = _semaphore(limit)
    if not semaphore.acquire(timeout=wait):
        raise AssistantCapacityError(
            "The assistant is busy right now. Please retry shortly."
        )
    try:
        yield
    finally:
        semaphore.release()


__all__ = ["AssistantCapacityError", "assistant_capacity_slot"]
