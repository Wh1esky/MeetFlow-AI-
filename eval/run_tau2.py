"""Launch a tau2-bench text run with the app's configured LLM provider.

The tau2 dependency/data environment is intentionally separate from the app
runtime. Install ``tau2`` into ``.venv-tau`` and point ``TAU2_DATA_DIR`` at the
tau2-bench checkout's ``data`` directory before running this helper.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from app import create_app, settings


ROOT = Path(__file__).resolve().parent.parent
TAU2_EXE = ROOT / ".venv-tau" / "Scripts" / "tau2.exe"


def main() -> int:
    if not TAU2_EXE.exists():
        raise SystemExit("tau2 environment not found; install tau2 into .venv-tau first.")
    if not (os.environ.get("TAU2_DATA_DIR") or "").strip():
        raise SystemExit(
            "Set TAU2_DATA_DIR to the tau2-bench data directory before running tau2."
        )
    app = create_app()
    with app.app_context():
        snapshot = settings.snapshot()
    env = os.environ.copy()
    env["OPENAI_API_KEY"] = (snapshot.get("llm_api_key") or "").strip()
    env["OPENAI_BASE_URL"] = (snapshot.get("llm_base_url") or "").strip()
    env["OPENAI_API_BASE"] = env["OPENAI_BASE_URL"]
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    command = [str(TAU2_EXE), *sys.argv[1:]]
    return subprocess.call(command, cwd=ROOT, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
