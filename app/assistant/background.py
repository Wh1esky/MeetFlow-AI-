"""Small background executor for optional Assistant side effects.

Memory extraction is deliberately off the request path: it may call a model
to extract candidate facts, but the user's answer is already persisted. The
executor is process-local and bounded; production deployments can replace it
with a durable queue without changing the proposal/approval contract.
"""
from __future__ import annotations

import logging
from concurrent.futures import Future, ThreadPoolExecutor

LOGGER = logging.getLogger("mom.assistant.background")

_executor = ThreadPoolExecutor(
    max_workers=2, thread_name_prefix="assistant-bg",
)


def schedule_memory_extraction(app, conversation_id: int, question: str) -> Future | None:
    from app.assistant.agent.memory_extraction import (
        maybe_extract_memory_candidates, memory_candidate_requested,
    )

    if not memory_candidate_requested(question):
        return None

    def _run() -> None:
        with app.app_context():
            from app.extensions import db

            try:
                maybe_extract_memory_candidates(conversation_id, question)
            except Exception:  # optional side effect; log and keep the turn
                LOGGER.warning(
                    "Background memory extraction failed for conversation %s",
                    conversation_id, exc_info=True,
                )
            finally:
                db.session.remove()

    return _executor.submit(_run)


def shutdown_background_tasks(wait: bool = True) -> None:
    _executor.shutdown(wait=wait, cancel_futures=not wait)


__all__ = ["schedule_memory_extraction", "shutdown_background_tasks"]
