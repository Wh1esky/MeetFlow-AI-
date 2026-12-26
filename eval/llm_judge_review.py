"""Run an explicit LLM-as-judge review of the seeded human audit cases.

The result is deliberately separate from human labels:

* audit JSONL files remain ``seeded_pending_human_review``;
* ``human_label`` and ``review_status`` are not touched;
* the output carries ``llm_judge_label`` plus model/reason metadata.

The judge provider is configured explicitly through ``EVAL_JUDGE_*`` (MiniMax
by default). It is an automated second opinion, separate from human labels;
when human labels exist, their agreement/kappa is reported as calibration.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv

from eval.common import (
    RESULTS_DIR, ROOT, extract_json_object, utc_stamp, write_result,
)
from eval.human_review import AUDITS, LABELS, build_packet, load_rows

DEFAULT_RESULTS = {
    "rag": RESULTS_DIR / "product_rag_faithfulness_audit.json",
    "agent": RESULTS_DIR / "agent_eval_full_x3.json",
}


def _result_index(audit: str, payload: dict) -> dict:
    if audit == "rag":
        records = payload.get("records") or []
    else:
        records = (payload.get("agent") or {}).get("cases") or []
    return {
        str(record.get("id")): record for record in records
        if isinstance(record, dict) and record.get("id")
    }


def _lookup_record(audit: str, row: dict, index: dict) -> dict | None:
    keys = (
        (row.get("source_case_id"), row.get("id"))
        if audit == "agent"
        else (row.get("id"), row.get("source_question_id"))
    )
    for key in keys:
        if key and str(key) in index:
            return index[str(key)]
    return None


def cohen_kappa(pairs: list[tuple[str, str]]) -> float | None:
    """Cohen's kappa for two categorical label lists, or None when undefined."""
    pairs = [(left, right) for left, right in pairs if left in LABELS and right in LABELS]
    total = len(pairs)
    if not total:
        return None
    observed = sum(left == right for left, right in pairs) / total
    left_counts = {label: sum(left == label for left, _ in pairs) for label in LABELS}
    right_counts = {label: sum(right == label for _, right in pairs) for label in LABELS}
    expected = sum(
        (left_counts[label] / total) * (right_counts[label] / total)
        for label in LABELS
    )
    if expected >= 1.0:
        return 1.0 if observed >= 1.0 else 0.0
    return round((observed - expected) / (1.0 - expected), 4)


def _confusion(pairs: list[tuple[str, str]]) -> dict[str, dict[str, int]]:
    matrix = {left: {right: 0 for right in LABELS} for left in LABELS}
    for left, right in pairs:
        if left in LABELS and right in LABELS:
            matrix[left][right] += 1
    return matrix


def _fixture_source_text(key: str) -> str:
    from eval.product_fixture import FILES, MEETINGS

    if key.startswith("file:"):
        item = FILES.get(key[5:])
        return str(item.get("content") or "") if item else ""
    if key.startswith("meeting:"):
        parts = key.split(":")
        item = MEETINGS.get(parts[1]) if len(parts) >= 3 else None
        if not item:
            return ""
        if parts[2] == "transcript":
            return str(item.get("transcript") or "")
        if parts[2] == "minutes":
            return str(item.get("minutes") or "")
    return ""


def _fixture_snapshot() -> str:
    """Compact structured evidence for tool-only Agent audit cases."""
    from eval.product_fixture import FILES, MEETINGS, PROJECT_NAME, TASKS

    snapshot = {
        "project_name": PROJECT_NAME,
        "project_start_date": "2026-02-02",
        "working_days": "Monday-Friday",
        "tasks": [
            {
                key: value.isoformat() if hasattr(value, "isoformat") else value
                for key, value in item.items()
            }
            for item in TASKS.values()
        ],
        "meetings": [
            {"title": item.get("title")} for item in MEETINGS.values()
        ],
        "files": [item.get("filename") for item in FILES.values()],
        "file_status": "ready",
    }
    return json.dumps(snapshot, ensure_ascii=False, indent=2)


def build_case_prompt(audit: str, case: dict, record: dict | None) -> str:
    model = case.get("model") or {}
    evidence = ""
    if audit == "rag" and record:
        chunks = record.get("gold_chunk_texts") or []
        if isinstance(chunks, list):
            evidence = "\n\n".join(str(item) for item in chunks[:3])
    elif audit == "agent":
        parts = []
        for key in case.get("expected_citations") or []:
            text = _fixture_source_text(str(key))
            if text:
                parts.append(f"[{key}]\n{text[:1600]}")
        source_case_id = str(case.get("source_case_id") or "")
        if source_case_id.startswith("tool_"):
            parts.append(
                "Evaluation fixture snapshot (structured tool source):\n"
                + _fixture_snapshot()
            )
        evidence = "\n\n".join(parts)
    payload = {
        "question": case.get("question"),
        "answerable": case.get("answerable", True),
        "required_answer_facts": case.get("expected_answer_facts") or [],
        "gold_claims": case.get("gold_claims") or [],
        "must_not_claim": case.get("must_not_claim") or [],
        "expected_citations": case.get("expected_citations") or [],
        "answer": str(model.get("answer") or "")[:4000],
        "tool_names": model.get("tool_calls") or [],
        "evidence_excerpt": evidence[:4000],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def parse_judge_response(content: str) -> dict:
    parsed = extract_json_object(content or "")
    if not isinstance(parsed, dict):
        raise ValueError("judge did not return a JSON object")
    raw_label = str(parsed.get("label") or "").strip().lower()
    label = {
        "faithful": "supported",
        "partially supported": "qualified",
        "partially_supported": "qualified",
        "partial": "qualified",
        "unfaithful": "unsupported",
        "unsupported_claim": "unsupported",
        "hallucinated": "unsupported",
        "supported": "supported",
        "qualified": "qualified",
        "unsupported": "unsupported",
    }.get(raw_label, raw_label)
    if label not in LABELS:
        raise ValueError(f"judge returned invalid label: {label!r}")
    return {
        "label": label,
        "reason": str(parsed.get("reason") or "")[:1000],
    }


def _judge_case(client, model: str, prompt: str, attempts: int = 3) -> dict:
    last_error = ""
    for attempt in range(1, attempts + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a strict faithfulness reviewer for a project assistant. "
                            "Judge whether the candidate answer is supported by the supplied "
                            "required facts, gold claims and evidence excerpt. Use supported "
                            "when the answer is faithful, qualified when part of it is "
                            "supported but a material qualification is needed, and unsupported "
                            "when a required fact is wrong/missing or a forbidden claim is "
                            "asserted. For an unanswerable question, supported means the "
                            "answer abstains. Do not treat the answer's own citations as "
                            "proof. Return ONLY JSON with keys label and reason."
                        ),
                    },
                    {"role": "user", "content": prompt + "\nReturn JSON now."},
                ],
                temperature=0.0,
                max_tokens=800,
            )
            content = response.choices[0].message.content or ""
            parsed = parse_judge_response(content)
            parsed["attempts"] = attempt
            return parsed
        except Exception as exc:  # network/schema failures are recorded per case
            last_error = f"{type(exc).__name__}: {exc}"
            time.sleep(0.5)
    return {
        "label": None,
        "reason": f"LLM judge failed: {last_error}",
        "attempts": attempts,
    }


def _review_audit(audit: str, client, model: str, result_path: Path) -> dict:
    rows = load_rows(AUDITS[audit])
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    packet = build_packet(audit, payload)
    packet_by_id = {case["id"]: case for case in packet["cases"]}
    records = _result_index(audit, payload)
    cases = []
    label_counts: dict[str, int] = {}
    agree = 0
    compared = 0
    pre_pairs: list[tuple[str, str]] = []
    human_pairs: list[tuple[str, str]] = []
    human_labeled = 0
    for row in rows:
        case = packet_by_id.get(row["id"], {})
        record = _lookup_record(audit, row, records)
        prompt = build_case_prompt(audit, case, record)
        judged = _judge_case(client, model, prompt)
        label = judged.get("label")
        if label in LABELS:
            label_counts[label] = label_counts.get(label, 0) + 1
        pre_review = (case.get("assistant_pre_review") or {}).get("suggested_label")
        if pre_review in LABELS and label in LABELS:
            compared += 1
            agree += int(pre_review == label)
            pre_pairs.append((str(pre_review), str(label)))
        human_label = row.get("human_label")
        if human_label in LABELS and label in LABELS:
            human_labeled += 1
            human_pairs.append((str(human_label), str(label)))
        cases.append({
            "id": row["id"],
            "question": row.get("question"),
            "answerable": row.get("answerable", True),
            "answer": ((case.get("model") or {}).get("answer") or "")[:4000],
            "assistant_pre_review_label": pre_review,
            "llm_judge_label": label,
            "llm_judge_reason": judged.get("reason", ""),
            "llm_judge_model": model,
            "llm_judge_attempts": judged.get("attempts", 0),
        })
        time.sleep(0.15)
    return {
        "audit": audit,
        "mode": "llm_judge",
        "model": model,
        "generated_at": utc_stamp(),
        "result_path": str(result_path),
        "cases": cases,
        "summary": {
            "total": len(cases),
            "judged": sum(1 for case in cases if case["llm_judge_label"] in LABELS),
            "label_counts": label_counts,
            "assistant_pre_review_compared": compared,
            "assistant_pre_review_agreement": (
                round(agree / compared, 4) if compared else None
            ),
            "assistant_pre_review_kappa": cohen_kappa(pre_pairs),
            "assistant_pre_review_confusion": _confusion(pre_pairs),
            "human_labeled": human_labeled,
            "human_agreement": (
                round(sum(left == right for left, right in human_pairs) / human_labeled, 4)
                if human_labeled else None
            ),
            "human_kappa": cohen_kappa(human_pairs),
            "human_confusion": _confusion(human_pairs),
        },
    }


def run_llm_judge(
    *,
    audits: list[str],
    result_paths: dict[str, Path] | None = None,
    output: str = "llm_judge_review.json",
    model: str = "",
) -> dict:
    # Always use the explicitly configured judge provider; never silently
    # fall back to the candidate generation model.
    load_dotenv(ROOT / ".env", override=False, encoding="utf-8-sig")
    api_key = os.environ.get("EVAL_JUDGE_API_KEY", "").strip()
    base_url = os.environ.get("EVAL_JUDGE_BASE_URL", "").strip()
    judge_model = model.strip() or os.environ.get("EVAL_JUDGE_MODEL", "").strip()
    if not api_key:
        raise RuntimeError(
            "EVAL_JUDGE_API_KEY is not configured; fill the MiniMax judge key in .env"
        )
    if not base_url or not judge_model:
        raise RuntimeError(
            "EVAL_JUDGE_BASE_URL and EVAL_JUDGE_MODEL must be configured"
        )
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=api_key, timeout=120)
    paths = dict(DEFAULT_RESULTS)
    if result_paths:
        paths.update({key: Path(value) for key, value in result_paths.items() if value})
    results = {}
    for audit in audits:
        path = paths.get(audit)
        if path is None or not path.exists():
            raise FileNotFoundError(f"Missing result file for {audit}: {path}")
        results[audit] = _review_audit(audit, client, judge_model, path)
    payload = {
        "status": "completed",
        "mode": "llm_judge",
        "model": judge_model,
        "judge_provider": base_url,
        "note": (
            "LLM-as-judge confirmation, not human review; human_label and "
            "review_status in the audit JSONL are unchanged."
        ),
        "generated_at": utc_stamp(),
        "audits": results,
    }
    write_result(output, payload)
    for audit, result in results.items():
        write_result(f"llm_judge_review_{audit}.json", result)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", choices=["rag", "agent", "all"], default="all")
    parser.add_argument("--rag-result", default="")
    parser.add_argument("--agent-result", default="")
    parser.add_argument("--output", default="llm_judge_review.json")
    parser.add_argument(
        "--model", default="",
        help="Judge model; defaults to EVAL_JUDGE_MODEL (MiniMax-M2).",
    )
    args = parser.parse_args()
    audits = ["rag", "agent"] if args.audit == "all" else [args.audit]
    result_paths = {}
    if args.rag_result:
        result_paths["rag"] = Path(args.rag_result)
    if args.agent_result:
        result_paths["agent"] = Path(args.agent_result)
    payload = run_llm_judge(
        audits=audits,
        result_paths=result_paths,
        output=args.output,
        model=args.model,
    )
    print(json.dumps({
        "status": payload["status"],
        "model": payload["model"],
        "output": args.output,
        "summaries": {
            audit: result["summary"]
            for audit, result in payload["audits"].items()
        },
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
