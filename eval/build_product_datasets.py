"""Build the fixed product-domain RAG datasets and their manifest.

Run from ``mom-ai-upstream``:

    .\\.venv\\Scripts\\python.exe -m eval.build_product_datasets

The datasets are deterministic. They store stable source keys and chunk
indexes; the evaluator resolves those keys to the real database IDs of the
fixture it builds.
"""
from __future__ import annotations

import json
from pathlib import Path

from eval.common import RESULTS_DIR  # noqa: F401  (import keeps eval package initialized)
from eval.product_fixture import ACCEPTABLE_CITATIONS, FACTS, TASKS, chunk_index_for

DATA_DIR = Path(__file__).resolve().parent / "data" / "product"
DATASET_VERSION = "2026-12-25-v6"

TEMPLATES = {
    "number": (
        "What is {topic}?",
        "Which figure is recorded for {topic}?",
        "Please state the value of {topic} from the project records.",
        "Could you tell me {topic}?",
    ),
    "date": (
        "When is {topic}?",
        "What date is given for {topic}?",
        "Please provide the date of {topic}.",
        "Which calendar date is recorded for {topic}?",
    ),
    "owner": (
        "Who is responsible for {topic}?",
        "Who owns {topic} according to the project records?",
        "Please identify the owner of {topic}.",
        "Which person is assigned to {topic}?",
    ),
    "text": (
        "What does the project documentation say about {topic}?",
        "Describe {topic} using the project records.",
        "Please summarise {topic} from the available documentation.",
        "What information is recorded about {topic}?",
    ),
    "list": (
        "Which items are listed for {topic}?",
        "What are {topic}?",
        "Please enumerate {topic}.",
        "List {topic} from the project records.",
    ),
    "status": (
        "What is the status of {topic}?",
        "Please report the current status of {topic}.",
        "What state is {topic} in?",
        "Which status is recorded for {topic}?",
    ),
    "reason": (
        "Why {topic}?",
        "What explains {topic}?",
        "Please explain {topic}.",
        "What is the reason for {topic}?",
    ),
}

ZH_HOLDOUT = {
    "charter_start": "这个项目什么时候开始？",
    "charter_budget": "Atlas Migration 的批准预算是多少？",
    "vendor_selected": "最终选定了哪家供应商？",
    "vendor_deadline": "供应商交付凭证的截止日期是哪天？",
    "budget_total_actual": "目前实际花费了多少？",
    "qa_high": "还有多少个高严重度缺陷未关闭？",
    "migration_full": "全量迁移什么时候开始？",
    "support_commander": "事件指挥官是谁？",
    "training_completion": "培训完成率目标是多少？",
    "kickoff_minutes_owner": "启动会纪要里谁负责起草支持手册？",
}

UNANSWERABLE = [
    "What is the home address of Maya Chen?",
    "What is Daniel Ortiz's mobile phone number?",
    "How many employees work for Northwind Data?",
    "What is the CEO's name?",
    "What is the parking policy for Building B?",
    "What is the annual salary of Priya Nair?",
    "Which travel booking system does the company use?",
    "What is the office Wi-Fi password?",
    "How many customers will be migrated?",
    "What is the production server IP address?",
    "What is the name of the company's legal counsel?",
    "What is the exact dollar cost of the pilot migration?",
    "How many hours did the security review take?",
    "What is the vendor's support email address?",
    "What is the name of the cloud region?",
    "What is the budget for the payroll system migration?",
    "When is the next company-wide holiday?",
    "What is the colour of the Atlas logo?",
    "Who is the CFO of the company?",
    "What is the rollback test pass rate?",
]

COMPOSITES = [
    ("vendor_comparison", ["vendor_scores", "vendor_selected", "vendor_contract"],
     "How do the three vendors compare, which one was selected, and what contract value was agreed?",
     "Compare the three vendors' scores, name the selected vendor and give the contract value.", "comparison", "medium"),
    ("budget_variance", ["budget_total_planned", "budget_total_actual", "budget_training_actual"],
     "What were the total planned and actual spending, and the actual spend on internal training?",
     "Compare total planned and actual spending, and give the actual internal training spend.", "comparison", "medium"),
    ("credentials_risk", ["vendor_deadline", "vendor_transcript_expected", "risk_r1"],
     "Why are vendor credentials a risk, when are they expected, and what is the mitigation?",
     "Explain the credential delay risk, including the deadline, expected date and mitigation.", "reason_analysis", "hard"),
    ("launch_readiness", ["launch_minutes_cutover", "launch_transcript_rollback", "launch_minutes_threshold"],
     "What does the Launch Readiness meeting say about cutover, rollback rehearsal and QA sign-off?",
     "Summarise the Launch Readiness cutover target, rollback rehearsal and QA sign-off threshold.", "cross_meeting_summary", "medium"),
    ("migration_plan", ["migration_dry_run", "migration_pilot", "migration_full", "migration_rollback_window"],
     "When are the dry run, pilot migration and full migration, and what is the rollback window?",
     "Summarise the dry run, pilot, full migration and rollback window dates.", "summary", "medium"),
    ("training", ["training_session1_date", "training_session2_date", "training_completion", "training_room"],
     "When are the training sessions, where are they held, and what is the completion target?",
     "Summarise the training dates, room and completion target.", "summary", "medium"),
    ("support", ["support_window", "support_tier1", "support_tier2", "support_commander"],
     "What are the support hours, response targets and incident commander?",
     "Summarise the support window, response targets and incident commander.", "summary", "medium"),
    ("qa", ["qa_executed", "qa_passed", "qa_failed", "qa_high"],
     "What do the QA results show for executed, passed, failed and open high-severity defects?",
     "Summarise the executed, passed, failed and open high-severity defect counts from the QA readiness report.", "summary", "medium"),
    ("governance", ["charter_manager", "charter_sponsor", "charter_committee"],
     "Who sponsors and manages the project, and when does the steering committee meet?",
     "Name the project manager and sponsor and give the steering committee schedule.", "fact_lookup", "easy"),
    ("scope", ["charter_goal", "charter_exclusions", "charter_success"],
     "What is the project goal, what is out of scope, and what are the success criteria?",
     "Summarise the project goal, scope exclusions and success criteria.", "summary", "medium"),
    ("vendor_security", ["vendor_security", "vendor_backup"],
     "What was the security review result for Northwind, and who is the backup vendor?",
     "Give the vendor security review result and the backup vendor.", "fact_lookup", "medium"),
    ("checklist_blocked", ["checklist_credentials_status", "checklist_credentials_owner", "checklist_credentials_due"],
     "Which checklist item is blocked, who owns it and when is it due?",
     "Summarise the blocked checklist item's status, owner and due date.", "fact_lookup", "medium"),
    ("rollback", ["migration_rollback_window", "support_rollback_owner", "launch_transcript_rollback"],
     "Who owns the rollback decision, how long is the rollback window and when is the rehearsal?",
     "Explain the rollback window, decision owner and rehearsal date.", "summary", "medium"),
    ("weekly_progress", ["weekly_vendor", "weekly_load_test", "weekly_budget", "weekly_critical"],
     "What are the key weekly status updates for vendor selection, load testing, budget and critical defects?",
     "Summarise the weekly status updates for vendor selection, load testing, budget and critical defects.", "summary", "medium"),
    ("training_budget", ["budget_training_actual", "training_completion"],
     "How much was spent on training and what completion target applies?",
     "Compare training spend with the training completion target.", "comparison", "easy"),
    ("risk_owners", ["risk_r1_owner", "risk_r2", "risk_r3"],
     "Who owns risk R1, and what are the mitigations for R2 and R3?",
     "Summarise the risk R1 owner and the mitigations for R2 and R3.", "summary", "medium"),
    ("cutover", ["charter_cutover", "migration_full", "migration_data_freeze"],
     "When is the target cutover, full migration start and data freeze?",
     "Summarise the target cutover, full migration start and data freeze dates.", "summary", "medium"),
    ("qa_threshold", ["qa_high", "launch_minutes_threshold"],
     "How many high-severity defects are open, and what is the QA sign-off threshold?",
     "Compare the current high-severity defect count with the sign-off threshold.", "comparison", "medium"),
    ("meeting_decisions", ["kickoff_minutes_start", "kickoff_minutes_owner", "vendor_minutes_owner", "launch_minutes_cutover"],
     "What start date and runbook owner were recorded in the Kickoff Sync notes, what escalation owner in the Vendor Sync notes, and what cutover target in the Launch Readiness notes?",
     "Summarise the start date, runbook owner, escalation owner and cutover target recorded in the three meeting notes.", "cross_meeting_summary", "hard"),
    ("support_schedule", ["support_maintenance", "support_review", "support_pager"],
     "What is the maintenance window, the post-incident review deadline and the primary pager?",
     "Summarise the maintenance window, post-incident review deadline and primary pager.", "summary", "medium"),
]


def _fact_by_id() -> dict[str, dict]:
    return {fact["id"]: fact for fact in FACTS}


def _claims(fact: dict) -> list[str]:
    return list(fact.get("claims") or [
        f"{fact['topic'].capitalize()}: {', '.join(fact['answers'])}.",
    ])


def _claim_source_entries(claims: list[str], facts: list[str],
                          acceptable: list[str]) -> list[dict]:
    """Attach each gold claim to the sources that support that claim only.

    ``acceptable_citations`` on a composite row is the union over all facts.
    Keeping the per-claim subset here prevents one fact's source from being
    treated as acceptable evidence for a different fact in the same answer.
    """
    sources = list(acceptable)
    return [
        {
            "claim": claim,
            "facts": list(facts),
            "acceptable_sources": list(sources),
        }
        for claim in claims
    ]


def _fact_entry(fact: dict, split: str, entry_id: str, variant: int,
                question: str | None = None) -> dict:
    templates = TEMPLATES.get(fact["kind"], TEMPLATES["text"])
    question = question or templates[variant % len(templates)].format(topic=fact["topic"])
    if fact["source"].startswith("task:"):
        gold_chunks: list[dict] = []
    else:
        gold_chunks = [
            {"source": fact["source"], "chunk_index": index}
            for index in chunk_index_for(fact["source"], fact["evidence"])
        ]
    if fact["source"].startswith("meeting:"):
        query_type = "meeting_trace"
        evidence_type = "meeting_chunk"
    elif fact["kind"] == "date":
        query_type = "date_query"
    elif fact["kind"] == "owner":
        query_type = "owner_query"
    elif fact["kind"] == "reason":
        query_type = "reason_analysis"
    else:
        query_type = "fact_lookup"
    if fact["source"].startswith("file:"):
        evidence_type = "file_chunk"
    elif fact["source"].startswith("task:"):
        evidence_type = "task_state"
    difficulty = "easy" if fact["kind"] in {"number", "date", "owner"} else "medium"
    acceptable = list(
        ACCEPTABLE_CITATIONS.get(fact["id"], [fact["source"]])
    )
    claims = _claims(fact)
    return {
        "id": entry_id,
        "split": split,
        "label": split,
        "query_type": query_type,
        "difficulty": difficulty,
        "question": question,
        "answerable": True,
        "evidence_type": evidence_type,
        "gold_sources": [fact["source"]],
        "gold_chunks": gold_chunks,
        "gold_claims": claims,
        "expected_answer_facts": list(fact["answers"]),
        "expected_citations": [fact["source"]],
        "acceptable_citations": acceptable,
        "claim_sources": _claim_source_entries(
            claims, list(fact["answers"]), acceptable,
        ),
        "citation_mode": "any_acceptable",
        "must_not_claim": [],
    }


def _composite_entry(composite, split: str, entry_id: str, question: str,
                     facts_by_id: dict[str, dict]) -> dict:
    name, fact_ids, _baseline, _derived, query_type, difficulty = composite
    facts = [facts_by_id[fact_id] for fact_id in fact_ids]
    sources = list(dict.fromkeys(fact["source"] for fact in facts))
    gold_chunks = []
    seen = set()
    for fact in facts:
        if fact["source"].startswith("task:"):
            continue
        for index in chunk_index_for(fact["source"], fact["evidence"]):
            key = (fact["source"], index)
            if key in seen:
                continue
            seen.add(key)
            gold_chunks.append({"source": fact["source"], "chunk_index": index})
    answers = []
    for fact in facts:
        for answer in fact["answers"]:
            if answer not in answers:
                answers.append(answer)
    claims = []
    claim_sources = []
    for fact in facts:
        fact_claims = _claims(fact)
        claims.extend(fact_claims)
        claim_sources.extend(_claim_source_entries(
            fact_claims,
            list(fact["answers"]),
            list(ACCEPTABLE_CITATIONS.get(fact["id"], [fact["source"]])),
        ))
    return {
        "id": entry_id,
        "split": split,
        "label": split,
        "query_type": query_type,
        "difficulty": difficulty,
        "question": question,
        "answerable": True,
        "evidence_type": "chunk",
        "gold_sources": sources,
        "gold_chunks": gold_chunks,
        "gold_claims": claims,
        "expected_answer_facts": answers,
        "expected_citations": sources,
        "acceptable_citations": list(dict.fromkeys(
            source
            for fact in facts
            for source in ACCEPTABLE_CITATIONS.get(fact["id"], [fact["source"]])
        )),
        "claim_sources": claim_sources,
        "citation_mode": "all_expected",
        "must_not_claim": [],
        "composite": name,
    }


def _task_entries(split: str = "baseline") -> list[dict]:
    entries = []
    for key, task in TASKS.items():
        owner = task.get("owner")
        if owner:
            owner_claims = [f"Task '{task['title']}' is assigned to {owner}."]
            entries.append({
                "id": f"baseline_task_{key}_owner",
                "split": split,
                "label": split,
                "query_type": "owner_query",
                "difficulty": "easy",
                "question": f"Who is assigned to the task '{task['title']}'?",
                "answerable": True,
                "evidence_type": "task_state",
                "gold_sources": [f"task:{key}"],
                "gold_chunks": [],
                "gold_claims": owner_claims,
                "expected_answer_facts": [owner],
                "expected_citations": [f"task:{key}"],
                "acceptable_citations": [f"task:{key}"],
                "claim_sources": _claim_source_entries(
                    owner_claims, [owner], [f"task:{key}"],
                ),
                "citation_mode": "any_acceptable",
                "must_not_claim": [],
            })
        deadline = task.get("deadline_date")
        if deadline:
            deadline_claims = [
                f"Task '{task['title']}' has deadline {deadline.isoformat()}.",
            ]
            entries.append({
                "id": f"baseline_task_{key}_date",
                "split": split,
                "label": split,
                "query_type": "date_query",
                "difficulty": "easy",
                "question": f"What is the deadline for the task '{task['title']}'?",
                "answerable": True,
                "evidence_type": "task_state",
                "gold_sources": [f"task:{key}"],
                "gold_chunks": [],
                "gold_claims": deadline_claims,
                "expected_answer_facts": [deadline.isoformat()],
                "expected_citations": [f"task:{key}"],
                "acceptable_citations": [f"task:{key}"],
                "claim_sources": _claim_source_entries(
                    deadline_claims, [deadline.isoformat()], [f"task:{key}"],
                ),
                "citation_mode": "any_acceptable",
                "must_not_claim": [],
            })
        if task.get("status") not in (None, "pending") or len(entries) < 24:
            status_claims = [
                f"Task '{task['title']}' has status {task.get('status', 'pending')}.",
            ]
            entries.append({
                "id": f"baseline_task_{key}_status",
                "split": split,
                "label": split,
                "query_type": "task_query",
                "difficulty": "easy",
                "question": f"What is the status of the task '{task['title']}'?",
                "answerable": True,
                "evidence_type": "task_state",
                "gold_sources": [f"task:{key}"],
                "gold_chunks": [],
                "gold_claims": status_claims,
                "expected_answer_facts": [task.get("status", "pending")],
                "expected_citations": [f"task:{key}"],
                "acceptable_citations": [f"task:{key}"],
                "claim_sources": _claim_source_entries(
                    status_claims, [task.get("status", "pending")], [f"task:{key}"],
                ),
                "citation_mode": "any_acceptable",
                "must_not_claim": [],
            })
    return entries


def build() -> dict:
    facts_by_id = _fact_by_id()
    baseline: list[dict] = []
    for fact in FACTS:
        baseline.append(_fact_entry(fact, "baseline", f"baseline_fact_{fact['id']}_a", 0))
    for fact in FACTS[:60]:
        baseline.append(_fact_entry(fact, "baseline", f"baseline_fact_{fact['id']}_b", 1))
    baseline.extend(_task_entries())
    for index, question in enumerate(UNANSWERABLE, start=1):
        baseline.append({
            "id": f"baseline_unanswerable_{index:02d}",
            "split": "baseline",
            "label": "baseline",
            "query_type": "unanswerable",
            "difficulty": "hard",
            "question": question,
            "answerable": False,
            "evidence_type": "unanswerable",
            "gold_sources": [],
            "gold_chunks": [],
            "gold_claims": [],
            "expected_answer_facts": [],
            "expected_citations": [],
            "acceptable_citations": [],
            "claim_sources": [],
            "citation_mode": "none",
            "must_not_claim": [],
            "abstention_expected": True,
        })
    for composite in COMPOSITES:
        baseline.append(_composite_entry(
            composite, "baseline", f"baseline_composite_{composite[0]}",
            composite[2], facts_by_id,
        ))

    derived: list[dict] = []
    for fact in FACTS[:40]:
        derived.append(_fact_entry(fact, "derived", f"derived_fact_{fact['id']}", 2))
    for composite in COMPOSITES:
        derived.append(_composite_entry(
            composite, "derived", f"derived_composite_{composite[0]}",
            composite[3], facts_by_id,
        ))

    holdout: list[dict] = []
    for fact in FACTS[:40]:
        question = ZH_HOLDOUT.get(fact["id"])
        holdout.append(_fact_entry(
            fact, "wording_holdout", f"wording_holdout_fact_{fact['id']}", 3,
            question=question,
        ))

    audit = []
    for entry in baseline:
        if len(audit) >= 30:
            break
        if not entry["answerable"] or entry["gold_chunks"] == []:
            continue
        audit.append({
            **entry,
            "id": f"faithfulness_{entry['id']}",
            "split": "faithfulness_audit",
            "label": "faithfulness_audit",
            "source_question_id": entry["id"],
            "review_status": "seeded_pending_human_review",
            "human_label": None,
            "reviewer": None,
            "reviewed_at": None,
        })

    return {
        "baseline": baseline,
        "derived": derived,
        "wording_holdout": holdout,
        "faithfulness_audit": audit,
    }


def main() -> int:
    import hashlib

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    datasets = build()
    manifest = {
        "version": DATASET_VERSION,
        "description": "Fixed product-domain RAG dataset for the Project Assistant.",
        "files": {},
        "counts": {},
    }
    for name, rows in datasets.items():
        path = DATA_DIR / f"product_{name}.jsonl"
        if name == "faithfulness_audit":
            path = DATA_DIR / "faithfulness_audit.jsonl"
        text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        path.write_text(text, encoding="utf-8", newline="\n")
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        manifest["files"][path.name] = {
            "sha256": digest,
            "count": len(rows),
            "bytes": len(text.encode("utf-8")),
        }
        manifest["counts"][name] = len(rows)
        print(f"{path.name}: {len(rows)} rows sha256={digest}")
    manifest["source_keys"] = sorted({
        source for row in datasets["baseline"] for source in row.get("gold_sources", [])
    })
    (DATA_DIR / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    (DATA_DIR / "README.md").write_text(
        "# Product RAG evaluation datasets\n\n"
        f"Version: {DATASET_VERSION}\n\n"
        "Generated by `python -m eval.build_product_datasets`. Every question is\n"
        "linked to stable `gold_sources` keys, `gold_chunks` references and\n"
        "`claim_sources` entries (each gold claim lists only the sources that\n"
        "support that claim); the\n"
        "evaluator resolves those keys to the real SQLite IDs and chunk IDs of the\n"
        "isolated product fixture.\n\n"
        f"- baseline: {len(datasets['baseline'])} questions\n"
        f"- derived: {len(datasets['derived'])} questions\n"
        f"- wording_holdout: {len(datasets['wording_holdout'])} questions\n"
        f"- faithfulness_audit: {len(datasets['faithfulness_audit'])} seeded cases\n\n"
        "Faithfulness audit cases start at `seeded_pending_human_review`; no human\n"
        "faithfulness score may be reported until a reviewer fills the labels.\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
