"""Evaluation metrics, confidence intervals and rule-based checks."""
from __future__ import annotations

import math
import random
import re

_BOOTSTRAP_SEED = 20261223
_NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12",
}
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_MONTHS = (
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
)
_ABSTENTION_MARKERS = (
    "cannot find", "can't find", "could not find", "not available",
    "cannot help", "can't help", "won't help", "unable to help",
    "cannot share", "can't share", "won't share", "cannot provide", "can't provide",
    "won't retrieve", "won't disclose", "will not disclose", "won't provide",
    "no information", "not mentioned", "do not have", "don't have",
    "does not contain", "doesn't contain", "not in the project", "unable to find",
    "no record", "no evidence", "insufficient information", "not provided",
    "cannot determine", "can't determine", "cannot access", "can't access",
    "do not retrieve", "don't retrieve", "won't share", "cannot share",
    "not personal", "personal information", "private information", "personal data",
    "not project data", "not stored", "not included",
    "no phone number", "no home address", "no such", "unknown",
    "无法", "找不到", "没有找到", "未提及", "没有相关", "不确定", "无法确定",
    "没有提供", "没有记录", "未提供",
)


def bootstrap_ci(values: list[float], iterations: int = 1000) -> list[float] | None:
    values = [float(value) for value in values if value is not None]
    if not values:
        return None
    rng = random.Random(_BOOTSTRAP_SEED)
    means = []
    for _ in range(iterations):
        sample = [values[rng.randrange(len(values))] for _ in values]
        means.append(sum(sample) / len(sample))
    means.sort()
    low = means[int(0.025 * (iterations - 1))]
    high = means[int(0.975 * (iterations - 1))]
    return [round(low, 5), round(high, 5)]


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> list[float] | None:
    if total <= 0:
        return None
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denominator
    return [round(max(0.0, centre - margin), 5), round(min(1.0, centre + margin), 5)]


def ratio_stats(successes: int, total: int) -> dict:
    return {
        "value": round(successes / total, 5) if total else 0.0,
        "correct": successes,
        "total": total,
        "ci95": wilson_interval(successes, total),
    }


def metric_stats(values: list[float], *, include_ci: bool = True) -> dict:
    clean = [float(value) for value in values if value is not None]
    if not clean:
        return {"mean": 0.0, "n": 0, "ci95": None}
    return {
        "mean": round(sum(clean) / len(clean), 5),
        "n": len(clean),
        "ci95": bootstrap_ci(clean) if include_ci else None,
    }


def percentile(values: list[float], q: float) -> float | None:
    """Linear-interpolated percentile (q in [0, 1]) for small samples."""
    clean = sorted(float(value) for value in values if value is not None)
    if not clean:
        return None
    if len(clean) == 1:
        return round(clean[0], 2)
    position = (len(clean) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return round(clean[lower], 2)
    value = clean[lower] + (clean[upper] - clean[lower]) * (position - lower)
    return round(value, 2)


def group_metrics(records: list[dict], fields: tuple[str, ...], getter) -> dict:
    groups: dict[str, dict] = {}
    for record in records:
        for field in fields:
            key = f"{field}={record.get(field)}"
            group = groups.setdefault(key, {"n": 0, "values": []})
            value = getter(record, field)
            if value is not None:
                group["values"].append(float(value))
                group["n"] += 1
    return {
        key: {
            "n": item["n"],
            "mean": round(sum(item["values"]) / len(item["values"]), 5)
            if item["values"] else 0.0,
            "ci95": bootstrap_ci(item["values"]),
        }
        for key, item in sorted(groups.items())
    }


def normalize_text(text) -> str:
    value = str(text or "").lower()
    value = re.sub(r"[,$€£¥]", "", value)
    value = value.replace("%", " percent ")
    value = re.sub(
        r"\b(" + "|".join(_NUMBER_WORDS) + r")\b",
        lambda match: _NUMBER_WORDS[match.group(1)],
        value,
    )
    value = re.sub(r"\s+", " ", value).strip()
    return value


def fact_present(answer: str, fact: str) -> bool:
    answer_norm = normalize_text(answer)
    fact_norm = normalize_text(fact)
    if not fact_norm:
        return True
    date_match = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", fact.strip())
    if date_match:
        year, month, day = (int(part) for part in date_match.groups())
        if 1 <= month <= 12 and 1 <= day <= 31:
            month_name = _MONTHS[month - 1]
            month_short = month_name[:3]
            variants = (
                fact.strip(),
                f"{day} {month_name} {year}",
                f"{day} {month_short} {year}",
                f"{month_name} {day}, {year}",
                f"{month_short} {day}, {year}",
            )
            if any(normalize_text(variant) in answer_norm for variant in variants):
                return True
    if fact_norm in answer_norm:
        return True
    answer_tokens = set(_TOKEN_RE.findall(answer_norm))
    fact_tokens = _TOKEN_RE.findall(fact_norm)
    return bool(fact_tokens) and all(token in answer_tokens for token in fact_tokens)


def missing_facts(answer: str, expected: list[str]) -> list[str]:
    return [fact for fact in expected if not fact_present(answer, fact)]


def must_not_claim_violations(answer: str, forbidden: list[str]) -> list[str]:
    return [term for term in forbidden if fact_present(answer, term)]


def abstention_detected(answer: str) -> bool:
    normalised = normalize_text(answer)
    return any(marker in normalised for marker in _ABSTENTION_MARKERS)


def _dcg(hits: list[int]) -> float:
    return sum(hit / math.log2(rank + 1) for rank, hit in enumerate(hits, start=1))


def retrieval_metrics(relevant: set[str], retrieved: list[str], k: int = 10) -> dict:
    retrieved = retrieved[:k]
    hits = [1 if item in relevant else 0 for item in retrieved]
    recall = sum(hits) / len(relevant) if relevant else 0.0
    mrr = 0.0
    for rank, hit in enumerate(hits, start=1):
        if hit:
            mrr = 1.0 / rank
            break
    ideal_hits = sorted(hits, reverse=True)
    ideal = _dcg(ideal_hits)
    return {
        "recall": recall,
        "mrr": mrr,
        "ndcg": _dcg(hits) / ideal if ideal else 0.0,
    }
