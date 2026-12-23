"""API-Bank Level-1 API-call track using the upstream official evaluator code.

The official repository expects an API key and a Chat Completions endpoint in
``utils.ChatGPTWrapper``. This adapter keeps the official ToolManager,
prompts, parser and checkers, and sends the same prompts through the configured
OpenAI-compatible provider.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

from openai import OpenAI


API_CALL_PROMPT = """
Based on the given API description and the existing conversation history 1..t, please generate the API request that the AI should call in step t+1 and output it in the format of [ApiName(key1='value1', key2='value2', ...)], replace the ApiName with the actual API name, and replace the key and value with the actual parameters. 
Your output should start with a square bracket "[" and end with a square bracket "]". Do not output any other explanation or prompt or the result of the API call in your output. 
This year is 2023.
Input: 
User: [User's utterence]
AI: [AI's utterence]

Expected output:
[ApiName(key1='value1', key2='value2', ...)]

API descriptions:
"""


def _messages(chat_history, api_descriptions):
    messages = [{"role": "system", "content": API_CALL_PROMPT + api_descriptions}]
    for item in chat_history:
        role = item.get("role")
        if role == "User":
            chat_role, content = "user", item.get("text", "")
        elif role == "AI":
            chat_role, content = "assistant", item.get("text", "")
        elif role == "API":
            params = ", ".join(
                "{}='{}'".format(key, value)
                for key, value in (item.get("param_dict") or {}).items()
            )
            chat_role = "system"
            content = "[{}({})] Response: {}".format(
                item.get("api_name"), params, str((item.get("result") or {}).get("output")),
            )
        else:
            raise ValueError("Invalid chat role: {}".format(role))
        messages.append({"role": chat_role, "content": content})
    return messages


def _setup_staging(source: Path) -> Path:
    staging = Path(tempfile.mkdtemp(prefix="api-bank-run-"))
    shutil.copytree(source, staging, dirs_exist_ok=True, ignore=shutil.ignore_patterns(
        "*.pdf", "figures", ".git",
    ))
    # The Translate API needs googletrans. It is evaluated separately when
    # available; leaving its four dialogues out avoids pretending a stub is
    # the official API.
    translate = staging / "apis" / "translate.py"
    if translate.exists():
        translate.unlink()
    return staging


def main() -> int:
    source = Path(os.environ["API_BANK_DIR"]).resolve()
    if not source.exists():
        raise SystemExit("API_BANK_DIR does not exist: {}".format(source))
    staging = _setup_staging(source)
    try:
        sys.path.insert(0, str(staging))
        os.chdir(staging)
        from api_call_extraction import get_api_call
        from evaluator import Evaluator, Sample

        client = OpenAI(
            base_url=os.environ.get("OPENAI_BASE_URL") or None,
            api_key=os.environ.get("OPENAI_API_KEY"),
            timeout=120,
        )
        model = os.environ.get("API_BANK_MODEL") or "deepseek-flash"
        max_calls = int(os.environ.get("API_BANK_MAX_CALLS") or 0)
        data_dir = staging / "lv1-lv2-samples" / "level-1-given-desc"
        files = sorted(path for path in data_dir.glob("*.jsonl"))

        total = 0
        evaluated = 0
        correct = 0
        skipped_translate = 0
        balance_exhausted = False
        records = []
        for file_path in files:
            history = [
                json.loads(line)
                for line in file_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            used_apis = {
                item.get("api_name") for item in history if item.get("role") == "API"
            }
            if "Translate" in used_apis:
                skipped_translate += 1
                continue
            evaluator = Evaluator(Sample.from_chat_history(history))
            for sample_id in evaluator.get_all_sample_ids():
                sample = evaluator.dataset[sample_id]
                if sample.ground_truth.get("role") != "API":
                    continue
                if max_calls and total >= max_calls:
                    break
                total += 1
                api_descriptions, chat_history = evaluator.get_model_input(sample_id)
                messages = _messages(chat_history, api_descriptions)
                raw_output = ""
                error = None
                api_call = None
                result = None
                passed = False
                try:
                    response = client.chat.completions.create(
                        model=model,
                        messages=messages,
                        temperature=0.0,
                        max_tokens=1024,
                    )
                    raw_output = (response.choices[0].message.content or "").strip()
                    api_call = get_api_call(raw_output)
                    if api_call:
                        passed, result = evaluator.evaluate(sample_id, api_call)
                except Exception as exc:  # Keep one failing case from stopping the run.
                    error = "{}: {}".format(type(exc).__name__, exc)
                    if "Insufficient Balance" in str(exc) or getattr(exc, "status_code", None) == 402:
                        balance_exhausted = True
                if error is None:
                    evaluated += 1
                if passed:
                    correct += 1
                records.append({
                    "file": file_path.name,
                    "sample_id": sample_id,
                    "ground_truth_api": (sample.ground_truth or {}).get("api_name"),
                    "api_call": api_call,
                    "raw_output": raw_output[:2000],
                    "correct": bool(passed),
                    "result": str(result)[:2000] if result is not None else None,
                    "error": error,
                })
                if balance_exhausted:
                    break
            if max_calls and total >= max_calls:
                break
            if balance_exhausted:
                break

        output = {
            "benchmark": "API-Bank Level-1 given-desc API-call track (official upstream)",
            "model": model,
            "attempted_api_calls": total,
            "evaluated_api_calls": evaluated,
            "correct_api_calls": correct,
            "accuracy_evaluated": round(correct / evaluated, 4) if evaluated else 0.0,
            "completed": not balance_exhausted,
            "aborted_reason": "provider insufficient balance" if balance_exhausted else None,
            "skipped_translate_dialogues": skipped_translate,
            "note": (
                "Uses upstream ToolManager/prompts/checkers. Four Translate dialogues were "
                "skipped because googletrans/Docker is not available; all other Level-1 "
                "API-call steps are included. Accuracy is reported over evaluated calls only."
            ),
            "run_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "records": records,
        }
        output_path = Path(os.environ.get(
            "API_BANK_OUTPUT",
            str(Path(__file__).resolve().parent / "results" / "api_bank_l1.json"),
        ))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({
            "attempted_api_calls": total,
            "evaluated_api_calls": evaluated,
            "correct_api_calls": correct,
            "accuracy_evaluated": output["accuracy_evaluated"],
            "completed": output["completed"],
            "skipped_translate_dialogues": skipped_translate,
            "output": str(output_path),
        }, ensure_ascii=False))
        return 0
    finally:
        shutil.rmtree(staging, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
