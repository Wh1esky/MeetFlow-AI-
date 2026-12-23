"""Human review workflow for seeded faithfulness audit files."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from eval.common import RESULTS_DIR, utc_stamp, write_result

DATA_DIR = Path(__file__).resolve().parent / "data" / "product"
AUDITS = {
    "rag": DATA_DIR / "faithfulness_audit.jsonl",
    "agent": DATA_DIR / "agent_faithfulness_audit.jsonl",
}
LABELS = ("supported", "qualified", "unsupported")


def load_rows(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def save_rows(path: Path, rows: list[dict]) -> None:
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    path.write_text(text, encoding="utf-8", newline="\n")


def set_label(path: Path, case_id: str, label: str, reviewer: str,
              note: str = "") -> dict:
    if label not in LABELS:
        raise ValueError(f"label must be one of {LABELS}")
    if not reviewer.strip():
        raise ValueError("reviewer is required")
    rows = load_rows(path)
    for row in rows:
        if row.get("id") == case_id:
            row["human_label"] = label
            row["review_status"] = "reviewed"
            row["reviewer"] = reviewer.strip()
            row["reviewed_at"] = utc_stamp()
            if note:
                row["review_note"] = note
            save_rows(path, rows)
            return row
    raise KeyError(f"Unknown audit case: {case_id}")


def _kappa(pairs: list[tuple[str, str]]) -> float | None:
    if not pairs:
        return None
    total = len(pairs)
    observed = sum(1 for left, right in pairs if left == right) / total
    left_counts = Counter(left for left, _ in pairs)
    right_counts = Counter(right for _, right in pairs)
    expected = sum(
        (left_counts[label] / total) * (right_counts[label] / total)
        for label in set(left_counts) | set(right_counts)
    )
    if expected >= 1.0:
        return 1.0
    return round((observed - expected) / (1 - expected), 4)


def summarize(rows: list[dict]) -> dict:
    reviewed = [row for row in rows if row.get("review_status") == "reviewed"]
    pending = [row for row in rows if row.get("review_status") != "reviewed"]
    labels = Counter(row.get("human_label") for row in reviewed)
    paired = [
        (row.get("judge_label"), row.get("human_label"))
        for row in reviewed
        if row.get("judge_label") in LABELS and row.get("human_label") in LABELS
    ]
    agreement = (
        round(sum(1 for left, right in paired if left == right) / len(paired), 4)
        if paired else None
    )
    return {
        "total": len(rows),
        "reviewed": len(reviewed),
        "pending": len(pending),
        "status": "reviewed" if rows and not pending else "pending",
        "label_counts": dict(labels),
        "judge_agreement": agreement,
        "judge_cohen_kappa": _kappa(paired),
        "judge_compared": len(paired),
        "human_faithfulness_reportable": bool(rows) and not pending,
    }


def report(audit: str) -> dict:
    path = AUDITS[audit]
    rows = load_rows(path)
    return {
        "audit": audit,
        "path": str(path.relative_to(Path(__file__).resolve().parent.parent)).replace("\\", "/"),
        "generated_at": utc_stamp(),
        **summarize(rows),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", choices=sorted(AUDITS), default="rag")
    parser.add_argument("--list-pending", action="store_true")
    parser.add_argument("--set", dest="case_id", default="")
    parser.add_argument("--label", choices=LABELS, default="")
    parser.add_argument("--reviewer", default="")
    parser.add_argument("--note", default="")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    path = AUDITS[args.audit]
    if args.list_pending:
        for row in load_rows(path):
            if row.get("review_status") != "reviewed":
                print(f"{row['id']}\t{row.get('question', '')[:140]}")
        return 0
    if args.case_id:
        if not args.label or not args.reviewer:
            parser.error("--set requires --label and --reviewer")
        set_label(path, args.case_id, args.label, args.reviewer, args.note)
    if args.report or not args.case_id:
        payload = report(args.audit)
        output = args.output or f"human_review_{args.audit}.json"
        write_result(output, payload)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
