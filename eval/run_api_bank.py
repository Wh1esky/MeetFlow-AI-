"""Launch the official API-Bank Level-1 API-call track with the app provider.

API-Bank's upstream source/data is external. Set ``API_BANK_DIR`` to an
API-Bank checkout before running. The launcher passes the configured
OpenAI-compatible provider settings to the evaluation helper.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from app import create_app, settings


ROOT = Path(__file__).resolve().parent.parent
BFCL_PYTHON = ROOT / ".venv-bfcl" / "Scripts" / "python.exe"
API_BANK_DIR = os.environ.get("API_BANK_DIR", "").strip()


def main() -> int:
    if not BFCL_PYTHON.exists():
        raise SystemExit("Evaluation environment .venv-bfcl not found.")
    if not API_BANK_DIR:
        raise SystemExit("Set API_BANK_DIR to an API-Bank checkout before running.")
    app = create_app()
    with app.app_context():
        snapshot = settings.snapshot()
    env = os.environ.copy()
    env["API_BANK_DIR"] = API_BANK_DIR
    env["API_BANK_MODEL"] = (snapshot.get("llm_model") or "").strip()
    env["OPENAI_API_KEY"] = (snapshot.get("llm_api_key") or "").strip()
    env["OPENAI_BASE_URL"] = (snapshot.get("llm_base_url") or "").strip()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    command = [
        str(BFCL_PYTHON),
        str(ROOT / "eval" / "api_bank_official.py"),
        *sys.argv[1:],
    ]
    return subprocess.call(command, cwd=ROOT, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
