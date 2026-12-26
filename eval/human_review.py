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


def _result_index(payload: dict) -> tuple[str | None, dict]:
    if isinstance(payload.get("agent"), dict) and "cases" in payload["agent"]:
        return "agent", {case["id"]: case for case in payload["agent"]["cases"]}
    if "records" in payload:
        return "rag", {
            record["id"]: record for record in payload["records"]
        }
    return None, {}


def _model_evidence(kind: str | None, record: dict | None) -> dict:
    if not record:
        return {}
    if kind == "rag":
        generation = record.get("generation") or {}
        claims = (generation.get("claims") or {}).get("claims") or []
        return {
            "answer": generation.get("answer"),
            "citation_evaluation": generation.get("citation_evaluation"),
            "claims": claims,
            "judge_labels": sorted({
                claim.get("label") for claim in claims
                if claim.get("label")
            }),
        }
    runs = record.get("runs") or []
    run = runs[0] if runs else {}
    citations = run.get("citations") or {}
    claims = []
    for turn in citations.get("per_turn") or []:
        claims.extend((turn.get("claims") or {}).get("claims") or [])
    return {
        "answer": run.get("answer"),
        "citations": citations,
        "claims": claims,
        "judge_labels": sorted({
            claim.get("label") for claim in claims
            if claim.get("label")
        }),
        "passed": run.get("passed"),
        "tool_calls": (run.get("tool") or {}).get("tool_names") or [],
    }


def _pre_review_suggestion(claims: list[dict]) -> dict:
    """Derive a transparent AI draft label from claim-level judge labels.

    This is deliberately a pre-review aid only; it never writes human_label
    and never changes review_status.
    """
    labels = [
        claim.get("label") for claim in claims
        if isinstance(claim, dict) and claim.get("label") in LABELS
    ]
    if not labels:
        return {
            "suggested_label": None,
            "basis": "no_claim_level_judge_labels",
        }
    if "unsupported" in labels:
        suggested = "unsupported"
    elif "qualified" in labels:
        suggested = "qualified"
    else:
        suggested = "supported"
    return {
        "suggested_label": suggested,
        "basis": "claim_label_rollup",
        "claim_labels": {
            label: labels.count(label) for label in LABELS if label in labels
        },
    }


def build_packet(audit: str, result_payload: dict | None = None) -> dict:
    path = AUDITS[audit]
    kind, index = _result_index(result_payload or {})
    rows = []
    for row in load_rows(path):
        keys = (
            [row.get("source_case_id"), row.get("id")]
            if audit == "agent"
            else [row.get("id"), row.get("source_question_id")]
        )
        record = next(
            (index[key] for key in keys if key and key in index),
            None,
        ) if kind else None
        evidence = _model_evidence(kind, record)
        rows.append({
            **row,
            "result_kind": kind,
            "result_found": record is not None,
            "model": evidence,
            "assistant_pre_review": _pre_review_suggestion(
                evidence.get("claims") or [],
            ),
        })
    return {
        "audit": audit,
        "generated_at": utc_stamp(),
        "reviewed": 0,
        "pending": len(rows),
        "assistant_pre_review_suggestions": sum(
            1 for row in rows
            if (row.get("assistant_pre_review") or {}).get("suggested_label")
        ),
        "cases": rows,
    }


def render_packet_markdown(packet: dict) -> str:
    lines = [
        f"# Human faithfulness review packet: {packet['audit']}",
        "",
        f"- generated: {packet['generated_at']}",
        f"- pending: {packet['pending']}",
        f"- AI pre-review suggestions available: {packet.get('assistant_pre_review_suggestions', 0)}",
        "- Fill the labels in the audit JSONL with `eval.human_review --set`;",
        "  this packet is a reading aid and does not change labels.",
        "- The suggested label is an AI draft derived from claim-level judge labels;",
        "  it is not a human label and is not counted in human audit metrics.",
        "",
    ]
    for row in packet["cases"]:
        lines += [
            f"## {row['id']}",
            "",
            f"Question: {row.get('question')}",
            "",
            "Gold claims:",
            *[f"- {item}" for item in row.get("gold_claims") or []],
            "",
            "Expected answer facts:",
            *[f"- {item}" for item in row.get("expected_answer_facts") or []],
            "",
            "Expected / acceptable citations:",
            f"- expected: {row.get('expected_citations') or []}",
            f"- acceptable: {row.get('acceptable_citations') or row.get('expected_citations') or []}",
            "",
            f"Model result found: {row.get('result_found')}",
        ]
        model = row.get("model") or {}
        if model:
            lines += [
                f"Answer: {str(model.get('answer') or '')[:2000]}",
                "",
            ]
            if model.get("claims"):
                lines.append("Claim-level judge labels:")
                for claim in model["claims"]:
                    lines.append(
                        f"- [{claim.get('label')}] {claim.get('claim')} "
                        f"(coverage={claim.get('coverage')})"
                    )
                lines.append("")
            if model.get("judge_labels"):
                lines.append(f"Judge label set: {model['judge_labels']}")
                lines.append("")
            pre_review = row.get("assistant_pre_review") or {}
            lines.append(
                f"AI pre-review suggested label (not human): "
                f"{pre_review.get('suggested_label')}"
            )
            lines.append(f"- basis: {pre_review.get('basis')}")
            lines.append("")
        lines += [
            "Human review labels:",
            "- [ ] supported",
            "- [ ] qualified",
            "- [ ] unsupported",
            "- reviewer:",
            "- note:",
            "",
        ]
    return "\n".join(lines)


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
    parser.add_argument(
        "--result", default="",
        help="Optional result JSON to pair model answers with audit seeds.",
    )
    parser.add_argument(
        "--packet", default="",
        help="Write a Markdown review packet to this path.",
    )
    parser.add_argument(
        "--packet-json", default="",
        help="Write the review packet JSON to this path.",
    )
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
    if args.packet or args.packet_json:
        result_payload = (
            json.loads(Path(args.result).read_text(encoding="utf-8"))
            if args.result else {}
        )
        packet = build_packet(args.audit, result_payload)
        if args.packet:
            packet_path = Path(args.packet)
            packet_path.parent.mkdir(parents=True, exist_ok=True)
            packet_path.write_text(
                render_packet_markdown(packet), encoding="utf-8", newline="\n",
            )
        if args.packet_json:
            packet_path = Path(args.packet_json)
            packet_path.parent.mkdir(parents=True, exist_ok=True)
            packet_path.write_text(
                json.dumps(packet, ensure_ascii=False, indent=2),
                encoding="utf-8", newline="\n",
            )
        if not args.report and not args.case_id:
            print(json.dumps({
                "audit": args.audit,
                "pending": packet["pending"],
                "packet": args.packet or None,
                "packet_json": args.packet_json or None,
            }, ensure_ascii=False))
            return 0
    if args.report or not args.case_id:
        payload = report(args.audit)
        output = args.output or f"human_review_{args.audit}.json"
        write_result(output, payload)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
