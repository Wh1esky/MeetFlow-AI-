"""Shared utilities for reproducible Agent evaluation runs.

Evaluation runs against a temporary copy of the configured local data directory,
so model settings are reused without writing evaluation fixtures into the app DB.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import re
import shutil
import sqlite3
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PUBLIC_DATA = ROOT / "eval" / "data" / "public"
RESULTS_DIR = ROOT / "eval" / "results"


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_json_object(text: str):
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        value = json.loads(raw)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        pass
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        value = json.loads(raw[start:end + 1])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def utc_stamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_result(name: str, payload: dict) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / name
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _source_data_dir() -> Path:
    from dotenv import load_dotenv
    from platformdirs import user_data_dir

    load_dotenv(ROOT / ".env", override=False, encoding="utf-8-sig")
    override = os.environ.get("MOM_DATA_DIR", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return Path(user_data_dir("MoM-AI", appauthor=False, roaming=False))


def _copy_database(source: Path, target: Path) -> None:
    if not source.exists():
        raise RuntimeError(
            f"No application database found at {source}. Start the application once first."
        )
    source_connection = sqlite3.connect(source)
    target_connection = sqlite3.connect(target)
    try:
        source_connection.backup(target_connection)
    finally:
        target_connection.close()
        source_connection.close()
    key = source.parent / "instance.key"
    if key.exists():
        shutil.copy2(key, target.parent / "instance.key")


@dataclass
class EvalEnvironment:
    app: object
    user: object
    user_id: int
    temp_dir: Path
    source_data_dir: Path
    metadata: dict

    def cleanup(self) -> None:
        from app.extensions import db

        with self.app.app_context():
            db.session.remove()
            db.engine.dispose()
        for handler in list(logging.getLogger().handlers):
            if isinstance(handler, logging.FileHandler):
                handler.close()
                logging.getLogger().removeHandler(handler)
        shutil.rmtree(self.temp_dir, ignore_errors=True)


def bootstrap_eval_app() -> EvalEnvironment:
    """Create an isolated app with the current provider settings and an eval user."""
    source_data = _source_data_dir()
    temp_dir = Path(tempfile.mkdtemp(prefix="mom-eval-"))
    source_db = source_data / "mom.db"
    _copy_database(source_db, temp_dir / "mom.db")
    os.environ["MOM_DATA_DIR"] = str(temp_dir)
    os.environ["CELERY_BROKER_URL"] = "memory://"
    os.environ["CELERY_RESULT_BACKEND"] = "cache+memory://"
    os.environ.pop("DATABASE_URL", None)

    from app import create_app, settings
    from app.extensions import db
    from app.models import User

    app = create_app()
    app.config.update(TESTING=True, WTF_CSRF_ENABLED=False, SETUP_COMPLETE=True)
    with app.app_context():
        user = User.query.filter_by(username="eval-agent").first()
        if user is None:
            user = User(
                username="eval-agent", email="eval-agent@example.invalid",
                role="admin", is_active=True,
            )
            user.set_password("eval-only-password")
            db.session.add(user)
            db.session.commit()
        user_id = user.id
        # deterministic local writes during evaluation
        settings.save({"assistant_async_indexing": "false"}, user_id=user.id)
        eval_temperature = os.environ.get("EVAL_LLM_TEMPERATURE", "").strip()
        if eval_temperature:
            settings.save({"llm_temperature": eval_temperature}, user_id=user.id)
        snapshot = settings.snapshot()
        from importlib.metadata import PackageNotFoundError, version
        from app.assistant.agent.instructions import AGENT_PROMPT_VERSION

        def package_version(name: str) -> str:
            try:
                return version(name)
            except PackageNotFoundError:
                return ""

        metadata = {
            "app_version": app.config.get("APP_VERSION", ""),
            "llm_provider": snapshot.get("llm_base_url", ""),
            "llm_model": snapshot.get("llm_model", ""),
            "llm_temperature": snapshot.get("llm_temperature", ""),
            "llm_max_output_tokens": snapshot.get("llm_max_output_tokens", ""),
            "llm_api_key_configured": bool((snapshot.get("llm_api_key") or "").strip()),
            "embedding_enabled": snapshot.get("embedding_enabled", "false"),
            "embedding_model": snapshot.get("embedding_model", ""),
            "retrieval_candidate_k": snapshot.get("retrieval_candidate_k", ""),
            "retrieval_rerank_k": snapshot.get("retrieval_rerank_k", ""),
            "retrieval_context_expansion": snapshot.get("retrieval_context_expansion", ""),
            "retrieval_per_source_limit": snapshot.get("retrieval_per_source_limit", ""),
            "retrieval_reranker": snapshot.get("retrieval_reranker", ""),
            "rerank_configured": bool(
                (snapshot.get("rerank_base_url") or "").strip()
                and (snapshot.get("rerank_model") or "").strip()
            ),
            "rerank_model": snapshot.get("rerank_model", ""),
            "judge_model": (
                os.environ.get("EVAL_JUDGE_MODEL", "").strip()
                if os.environ.get("EVAL_JUDGE_ENABLED", "").strip().lower()
                in {"1", "true", "yes", "on"}
                else ""
            ),
            "judge_mode": (
                "independent"
                if os.environ.get("EVAL_JUDGE_ENABLED", "").strip().lower()
                in {"1", "true", "yes", "on"}
                and os.environ.get("EVAL_JUDGE_MODEL", "").strip()
                else "rules_only"
            ),
            "assistant_prompt_version": AGENT_PROMPT_VERSION,
            "assistant_orchestrator": "hybrid",
            "agent_framework": "pydantic-ai",
            "agent_framework_version": package_version("pydantic-ai-slim"),
            "agent_memory_version": package_version("pydantic-ai-harness"),
            "openai_sdk_version": package_version("openai"),
            "evaluation_harness_version": "eval-v3",
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "sqlite_version": sqlite3.sqlite_version,
            "interpreter": Path(sys.executable).name,
        }
    return EvalEnvironment(
        app=app, user=user, user_id=user_id, temp_dir=temp_dir,
        source_data_dir=source_data,
        metadata=metadata,
    )


def dataset_sha(path: Path) -> str:
    return sha256_file(path)


def relative_data(path: Path) -> str:
    return str(path.relative_to(PUBLIC_DATA)).replace("\\", "/")
