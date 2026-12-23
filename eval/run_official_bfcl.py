"""Launch the official BFCL evaluator with the app's configured LLM provider.

The official BFCL dependency stack is large and is installed separately in
``.venv-bfcl``. This launcher reads the application settings (including the
encrypted provider credential) and passes them to that separate environment
without writing the key to disk.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from app import create_app, settings


ROOT = Path(__file__).resolve().parent.parent
BFCL_ROOT = ROOT / "eval" / "official_bfcl"
BFCL_PYTHON = ROOT / ".venv-bfcl" / "Scripts" / "python.exe"


def main() -> int:
    if not BFCL_PYTHON.exists():
        raise SystemExit(
            "Official BFCL environment not found. Create .venv-bfcl and install "
            "bfcl-eval==2026.3.23 + soundfile first."
        )
    BFCL_ROOT.mkdir(parents=True, exist_ok=True)
    app = create_app()
    with app.app_context():
        snapshot = settings.snapshot()
    env = os.environ.copy()
    env["DEEPSEEK_API_KEY"] = (snapshot.get("llm_api_key") or "").strip()
    env["BFCL_LLM_BASE_URL"] = (snapshot.get("llm_base_url") or "").strip()
    env["BFCL_LLM_MODEL"] = (snapshot.get("llm_model") or "").strip()
    # BFCL's generic OpenAI-compatible parent handler builds its client from
    # these variables before our DeepSeek handler replaces the client.
    env["OPENAI_API_KEY"] = env["DEEPSEEK_API_KEY"]
    env["OPENAI_BASE_URL"] = env["BFCL_LLM_BASE_URL"]
    env["BFCL_PROJECT_ROOT"] = str(BFCL_ROOT)
    # BFCL opens its public JSONL files with the platform default encoding.
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    command = [
        str(BFCL_PYTHON),
        str(ROOT / "eval" / "bfcl_official.py"),
        *sys.argv[1:],
    ]
    return subprocess.call(command, cwd=ROOT, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
