"""Unofficial BFCL v4 simple_python native-tool-calling probe.

This uses the public BFCL questions, native chat-completions tools and possible
answers. It measures the configured model's function-selection and argument
accuracy; it is not the official BFCL AST/executable score.
"""
from __future__ import annotations

import argparse
import json
import re

from eval.common import (
    PUBLIC_DATA, bootstrap_eval_app, load_jsonl,
    relative_data, sha256_file, utc_stamp, write_result,
)

QUESTION_FILE = PUBLIC_DATA / "bfcl" / "BFCL_v4_simple_python.json"
ANSWER_FILE = PUBLIC_DATA / "bfcl" / "BFCL_v4_simple_python_answer.json"


def _canonical(value):
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, (int, float)):
        return ("number", float(value))
    if isinstance(value, str):
        return ("str", value)
    if isinstance(value, list):
        return ("list", tuple(_canonical(item) for item in value))
    if isinstance(value, dict):
        return ("dict", tuple(sorted((key, _canonical(item)) for key, item in value.items())))
    if value is None:
        return ("null", None)
    return (type(value).__name__, str(value))


def _matches_predicted_value(predicted, acceptable) -> bool:
    allowed = acceptable if isinstance(acceptable, list) else [acceptable]
    return any(_canonical(predicted) == _canonical(item) for item in allowed)


def _call_matches(predicted: dict, gold: dict) -> bool:
    if predicted.get("name") not in gold:
        return False
    predicted_args = predicted.get("arguments")
    if not isinstance(predicted_args, dict):
        return False
    gold_args = gold[predicted["name"]]
    if not isinstance(gold_args, dict):
        return False
    for key, acceptable in gold_args.items():
        if key not in predicted_args:
            allowed = acceptable if isinstance(acceptable, list) else [acceptable]
            if not any(item == "" for item in allowed):
                return False
            continue
        if not _matches_predicted_value(predicted_args[key], acceptable):
            return False
    for key in predicted_args:
        if key not in gold_args:
            return False
    return True


def _answers_match(predicted_calls: list[dict], gold_options: list[dict]) -> bool:
    if len(predicted_calls) == 0 or not gold_options:
        return False
    for gold in gold_options:
        if len(gold) != 1:
            continue
        name, expected_args = next(iter(gold.items()))
        if _call_matches(predicted_calls[0], {name: expected_args}):
            return True
    return False


def _iter_messages(value):
    if isinstance(value, dict):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from _iter_messages(item)


def _selection_matches(predicted_calls: list[dict], gold_options: list[dict]) -> bool:
    predicted_names = [call.get("name") for call in predicted_calls]
    for gold in gold_options:
        if predicted_names == list(gold):
            return True
    return False


_SCHEMA_TYPES = {
    "dict": "object",
    "list": "array",
    "tuple": "array",
    "float": "number",
    "int": "integer",
    "str": "string",
    "bool": "boolean",
}


def _normalise_schema(value):
    """Convert BFCL's Python-style types to JSON Schema types for native tools."""
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if key == "type" and isinstance(item, str):
                mapped = _SCHEMA_TYPES.get(item, item)
                if mapped in {"object", "array", "number", "integer", "string", "boolean", "null"}:
                    result[key] = mapped
                continue
            result[key] = _normalise_schema(item)
        return result
    if isinstance(value, list):
        return [_normalise_schema(item) for item in value]
    return value


def _native_messages(question) -> list[dict]:
    messages = []
    for message in _iter_messages(question):
        role = str(message.get("role") or "user")
        if role not in {"system", "user", "assistant"}:
            continue
        content = message.get("content")
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False) if content is not None else ""
        messages.append({"role": role, "content": content})
    return messages or [{"role": "user", "content": ""}]


def _safe_tool_name(name: str, used: set[str]) -> str:
    base = re.sub(r"[^a-zA-Z0-9_-]", "_", name) or "tool"
    candidate = base
    suffix = 2
    while candidate in used:
        candidate = f"{base}_{suffix}"
        suffix += 1
    return candidate


def _native_tools(functions) -> tuple[list[dict], dict[str, str]]:
    tools = []
    names = {}
    used = set()
    for function in functions:
        if not isinstance(function, dict) or not function.get("name"):
            continue
        original_name = str(function["name"])
        safe_name = _safe_tool_name(original_name, used)
        used.add(safe_name)
        names[safe_name] = original_name
        parameters = _normalise_schema(function.get("parameters") or {"type": "object", "properties": {}})
        if parameters.get("type") != "object":
            parameters = {"type": "object", "properties": parameters.get("properties", {})}
        tools.append({
            "type": "function",
            "function": {
                "name": safe_name,
                "description": function.get("description") or "",
                "parameters": parameters,
            },
        })
    return tools, names


def run_tool_calling_eval(env, limit: int = 20) -> dict:
    app = env.app
    questions = {row["id"]: row for row in load_jsonl(QUESTION_FILE)}
    answers = {row["id"]: row["ground_truth"] for row in load_jsonl(ANSWER_FILE)}
    ordered_ids = [row["id"] for row in load_jsonl(QUESTION_FILE)][:limit]
    with app.app_context():
        from app import settings
        from openai import OpenAI

        snapshot = settings.snapshot()
        client = OpenAI(
            base_url=(snapshot.get("llm_base_url") or "").strip() or None,
            api_key=(snapshot.get("llm_api_key") or "").strip(),
        )
        records = []
        for item_id in ordered_ids:
            question = questions[item_id]
            gold_options = answers.get(item_id, [])
            try:
                tools, names = _native_tools(question.get("function", []))
                request = {
                    "model": (snapshot.get("llm_model") or "").strip(),
                    "messages": _native_messages(question.get("question", [])),
                    "temperature": float(snapshot.get("llm_temperature") or 0.2),
                    "max_tokens": int(snapshot.get("llm_max_output_tokens") or 4000),
                }
                if tools:
                    request["tools"] = tools
                response = client.chat.completions.create(**request)
                message = response.choices[0].message
                predicted_calls = []
                for call in message.tool_calls or []:
                    function = getattr(call, "function", None)
                    if function is None:
                        continue
                    try:
                        arguments = json.loads(function.arguments or "{}")
                    except (TypeError, ValueError):
                        arguments = {}
                    predicted_calls.append({
                        "name": names.get(function.name, function.name),
                        "arguments": arguments,
                    })
                selection_ok = _selection_matches(predicted_calls, gold_options)
                answer_ok = _answers_match(predicted_calls, gold_options)
                records.append({
                    "id": item_id,
                    "selection_correct": selection_ok,
                    "args_correct": answer_ok,
                    "predicted": predicted_calls,
                    "gold": gold_options,
                    "raw_response": json.dumps(
                        [{"name": call["name"], "arguments": call["arguments"]} for call in predicted_calls],
                        ensure_ascii=False,
                    )[:500],
                })
            except Exception as exc:
                records.append({
                    "id": item_id,
                    "selection_correct": False,
                    "args_correct": False,
                    "error": f"{type(exc).__name__}: {exc}",
                })
        total = len(records)
        return {
            "benchmark": "BFCL v4 simple_python (unofficial native-tool probe)",
            "metric_definition": {
                "selection_accuracy": "function-name sequence exactly matches a possible answer",
                "argument_accuracy": "single call matches a possible answer's function and allowed argument values",
                "note": "not the official BFCL AST/executable score; uses native chat-completions tools; first N public cases",
            },
            "data": {
                "questions": relative_data(QUESTION_FILE),
                "answers": relative_data(ANSWER_FILE),
                "questions_sha256": sha256_file(QUESTION_FILE),
                "answers_sha256": sha256_file(ANSWER_FILE),
            },
            "examples_evaluated": total,
            "selection_accuracy": round(
                sum(1 for record in records if record["selection_correct"]) / total, 5,
            ) if total else 0.0,
            "argument_accuracy": round(
                sum(1 for record in records if record["args_correct"]) / total, 5,
            ) if total else 0.0,
            "errors": sum(1 for record in records if record.get("error")),
            "environment": env.metadata,
            "run_at": utc_stamp(),
            "records": records,
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    env = bootstrap_eval_app()
    try:
        with env.app.app_context():
            result = run_tool_calling_eval(env, limit=args.limit)
        write_result("tool_calling_bfcl.json", result)
        print(json.dumps({
            "selection_accuracy": result["selection_accuracy"],
            "argument_accuracy": result["argument_accuracy"],
            "errors": result["errors"],
            "examples_evaluated": result["examples_evaluated"],
        }, ensure_ascii=False))
    finally:
        env.cleanup()


if __name__ == "__main__":
    main()
