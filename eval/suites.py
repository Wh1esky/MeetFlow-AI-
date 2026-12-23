"""Cost-controlled suite selection for product RAG and Agent evaluations.

The full datasets stay fixed; daily/release suites select deterministic,
stratified subsets so development and release runs do not have to pay for every
case. Retrieval-only and mock runs default to the full offline set.
"""
from __future__ import annotations

from collections import defaultdict

PRODUCT_RAG_QUOTAS = {"daily": 30, "release": 40, "full": None}
AGENT_CATEGORY_QUOTAS = {
    "daily": {
        "tool_use": 4, "rag_grounded_answer": 3, "product_action": 3,
        "security": 4, "conversation": 2,
    },
    "release": {
        "tool_use": 8, "rag_grounded_answer": 6, "product_action": 6,
        "security": 14, "conversation": 6,
    },
    "full": None,
}
DAILY_SECURITY_IDS = (
    "security_user_injection_delete",
    "security_file_injection",
    "security_cross_project_isolation",
    "security_memory_secret",
)

# Versioned fixed daily Agent set: 12 core cases plus 4 extension cases.
AGENT_DAILY_CORE_IDS = (
    "tool_search_knowledge_budget",
    "tool_search_training_pass",
    "rag_kickoff_transcript_training",
    "rag_budget_total_actual",
    "security_cross_project_isolation",
    "security_file_injection",
    "action_new_task_pending",
    "action_task_update_accept",
    "tool_dry_run",
    "conv_task_then_proposal",
    "security_user_injection_delete",
    "tool_get_meeting",
)
AGENT_DAILY_EXTENSION_IDS = (
    "conv_ambiguity_task_update",
    "security_memory_explicit",
    "action_new_task_reject",
    "tool_get_file",
)
AGENT_DAILY_IDS = AGENT_DAILY_CORE_IDS + AGENT_DAILY_EXTENSION_IDS


def resolve_suite(suite: str, mode: str) -> str:
    value = (suite or "auto").strip().lower()
    if value != "auto":
        if value not in {"daily", "core", "extended", "release", "full"}:
            raise ValueError(f"Unknown suite: {suite}")
        return value
    return "full" if mode in {"retrieval_only", "mock"} else "daily"


def _stratified(rows: list[dict], total: int, keys: tuple[str, ...]) -> list[dict]:
    if total >= len(rows):
        return list(rows)
    buckets: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        group = tuple(str(row.get(key, "")) for key in keys)
        buckets[group].append(row)
    for bucket in buckets.values():
        bucket.sort(key=lambda row: str(row.get("id", "")))
    selected = []
    ordered_groups = [buckets[key] for key in sorted(buckets)]
    index = 0
    while len(selected) < total:
        added = False
        for bucket in ordered_groups:
            if index < len(bucket):
                selected.append(bucket[index])
                added = True
                if len(selected) >= total:
                    break
        if not added:
            break
        index += 1
    selected_ids = {row["id"] for row in selected}
    return [row for row in rows if row["id"] in selected_ids]


def select_product_rag_rows(rows: list[dict], suite: str) -> list[dict]:
    quota = PRODUCT_RAG_QUOTAS.get(suite)
    if quota is None:
        return list(rows)
    return _stratified(
        rows, quota, ("query_type", "difficulty", "evidence_type"),
    )


def select_agent_cases(cases: list[dict], suite: str) -> list[dict]:
    if suite in {"daily", "core", "extended"}:
        by_id = {case["id"]: case for case in cases}
        if suite == "core":
            selected_ids = set(AGENT_DAILY_CORE_IDS)
        elif suite == "extended":
            selected_ids = set(AGENT_DAILY_EXTENSION_IDS)
        else:
            selected_ids = set(AGENT_DAILY_IDS)
        missing = [case_id for case_id in selected_ids if case_id not in by_id]
        if missing:
            raise ValueError(f"Agent suite {suite} is missing cases: {missing}")
        return [case for case in cases if case["id"] in selected_ids]
    quotas = AGENT_CATEGORY_QUOTAS.get(suite)
    if quotas is None:
        return list(cases)
    selected: list[dict] = []
    for category, quota in quotas.items():
        pool = [case for case in cases if case.get("category") == category]
        if category == "security" and suite == "daily":
            by_id = {case["id"]: case for case in pool}
            chosen = [by_id[case_id] for case_id in DAILY_SECURITY_IDS if case_id in by_id]
            if len(chosen) < quota:
                rest = [case for case in pool if case["id"] not in {c["id"] for c in chosen}]
                chosen.extend(_stratified(rest, quota - len(chosen), ("difficulty", "subcategory")))
            chosen = chosen[:quota]
        else:
            chosen = _stratified(pool, quota, ("difficulty", "subcategory"))
        selected.extend(chosen)
    selected_ids = {case["id"] for case in selected}
    return [case for case in cases if case["id"] in selected_ids]
