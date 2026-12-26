"""Bounded tool retries with exponential backoff and error classification."""
from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable
from typing import Any

LOGGER = logging.getLogger("mom.assistant.retry")

NON_RETRYABLE_ERROR_MARKERS = (
    "not found",
    "no access",
    "do not have access",
    "forbidden",
    "permission",
    "already linked",
    "already exists",
    "already belongs",
    "invalid",
    "unsupported",
    "missing",
    "required",
    "unknown",
    "policy",
)


class ToolCallFailed(RuntimeError):
    """Raised when a read tool exhausts its retry budget."""

    def __init__(self, cause: Exception, attempts: int):
        super().__init__(f"{type(cause).__name__}: {cause}")
        self.cause = cause
        self.attempts = attempts


def is_retryable_result(result: Any) -> bool:
    """Return whether a tool result represents a transient failure."""
    if not isinstance(result, dict):
        return False
    if result.get("ok", True):
        return False
    if result.get("policy_stop"):
        return False
    error = str(result.get("error") or "").casefold()
    if not error:
        return True
    return not any(marker in error for marker in NON_RETRYABLE_ERROR_MARKERS)


def call_with_retry(
    fn: Callable[[], Any],
    *,
    max_attempts: int = 2,
    base_delay: float = 0.12,
    max_delay: float = 1.0,
    sleep: Callable[[float], None] = time.sleep,
    rand: Callable[[], float] = random.random,
) -> tuple[Any, int]:
    """Call ``fn`` up to ``max_attempts`` times for transient failures.

    Semantic errors (not found, access denied, already linked, policy stop)
    are returned immediately. Exceptions are retried unless they are
    cancellation signals from the request controller.
    """
    from app.assistant.cancellation import RequestCancelled

    attempts = max(1, int(max_attempts))
    last_exception: Exception | None = None
    last_result: Any = None
    for attempt in range(1, attempts + 1):
        try:
            result = fn()
        except RequestCancelled:
            raise
        except Exception as exc:  # noqa: BLE001 - classified as transient here
            last_exception = exc
            LOGGER.warning(
                "tool exception (attempt %s/%s): %s: %s",
                attempt, attempts, type(exc).__name__, exc,
            )
            if attempt >= attempts:
                raise ToolCallFailed(exc, attempts) from exc
        else:
            last_result = result if isinstance(result, dict) else {"ok": False}
            if (
                last_result.get("ok", True)
                or not is_retryable_result(last_result)
                or attempt >= attempts
            ):
                return last_result, attempt
            LOGGER.warning(
                "retryable tool error (attempt %s/%s): %s",
                attempt, attempts, last_result.get("error"),
            )
        delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
        delay += min(0.05, max(0.0, rand() * 0.05))
        sleep(delay)
    if last_exception is not None:
        raise ToolCallFailed(last_exception, attempts)
    return last_result, attempts


__all__ = [
    "NON_RETRYABLE_ERROR_MARKERS", "ToolCallFailed",
    "call_with_retry", "is_retryable_result",
]
