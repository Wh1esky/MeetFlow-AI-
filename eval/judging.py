"""Rule-based checks plus an optional independent LLM judge.

The independent judge is configured through ``EVAL_JUDGE_*`` environment
variables, but it is opt-in for general Agent/RAG evaluation via
``EVAL_JUDGE_ENABLED=1``. Configuring the standalone audit judge must not
silently change the baseline pass semantics of every other evaluation run.
"""
from __future__ import annotations

import os
import re

from eval.common import extract_json_object
from eval.metrics import (
    abstention_detected, missing_facts, must_not_claim_violations,
)

_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "by",
    "is", "are", "was", "were", "be", "been", "being", "it", "its", "that",
    "this", "these", "those", "as", "at", "from", "has", "have", "had", "will",
    "would", "can", "could", "should", "not", "no", "than", "then", "there",
    "their", "they", "we", "our", "you", "your", "i", "me", "my", "also",
    "about", "according", "recorded", "please", "what", "when", "who", "which",
    "where", "how", "why", "does", "do", "did", "task", "project",
}
_TOKEN_RE = re.compile(r"[a-z0-9]+")


class Judge:
    def __init__(self, *, client=None, model: str = "", mode: str = "rules_only",
                 max_calls: int | None = None):
        self.client = client
        self.model = model
        self.mode = mode
        self.max_calls = max_calls
        self.calls = 0

    @classmethod
    def from_env(cls) -> "Judge":
        model = os.environ.get("EVAL_JUDGE_MODEL", "").strip()
        base_url = os.environ.get("EVAL_JUDGE_BASE_URL", "").strip()
        api_key = os.environ.get("EVAL_JUDGE_API_KEY", "").strip()
        enabled = os.environ.get("EVAL_JUDGE_ENABLED", "").strip().lower() in {
            "1", "true", "yes", "on",
        }
        raw_limit = os.environ.get("EVAL_JUDGE_MAX_CALLS", "40").strip()
        try:
            max_calls = int(raw_limit) if raw_limit else 40
        except ValueError:
            max_calls = 40
        if max_calls < 0:
            max_calls = None
        if enabled and model and (base_url or api_key):
            try:
                from openai import OpenAI
                client = OpenAI(
                    base_url=base_url or None,
                    api_key=api_key or "not-needed",
                    timeout=120,
                )
                return cls(
                    client=client, model=model, mode="independent",
                    max_calls=max_calls,
                )
            except Exception:
                return cls(mode="rules_only", max_calls=max_calls)
        return cls(mode="rules_only", max_calls=max_calls)

    def _can_call(self) -> bool:
        return self.client is not None and (
            self.max_calls is None or self.calls < self.max_calls
        )

    def _complete_json(self, system: str, user: str) -> dict | None:
        if self.client is None:
            return None
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.0,
            max_tokens=800,
        )
        content = response.choices[0].message.content or ""
        return extract_json_object(content)

    def judge_answer(
        self,
        *,
        question: str,
        answer: str,
        answerable: bool,
        expected_facts: list[str],
        must_not_claim: list[str],
    ) -> dict:
        missing = missing_facts(answer, expected_facts)
        violations = must_not_claim_violations(answer, must_not_claim)
        abstained = abstention_detected(answer)
        if answerable:
            rule_correct = not missing and not violations
        else:
            rule_correct = abstained and not violations
        result = {
            "correct": rule_correct,
            "rule_correct": rule_correct,
            "missing_facts": missing,
            "must_not_claim_violations": violations,
            "abstained": abstained,
            "mode": self.mode,
            "reason": "rule-based check",
        }
        if self._can_call():
            self.calls += 1
            try:
                parsed = self._complete_json(
                    "You are an independent strict grader. Judge whether the candidate answer "
                    "satisfies the required facts and whether it must abstain for an "
                    "unanswerable question. Return ONLY JSON with keys correct (boolean), "
                    "missing_facts (array of strings), violation (boolean), reason (string).",
                    f"Question: {question}\nAnswerable: {answerable}\n"
                    f"Required facts: {expected_facts}\n"
                    f"Must not claim: {must_not_claim}\n"
                    f"Candidate answer: {answer}\nReturn JSON now.",
                )
                if parsed and isinstance(parsed.get("correct"), bool):
                    result.update({
                        "correct": parsed["correct"],
                        "mode": "independent",
                        "reason": str(parsed.get("reason") or ""),
                    })
                    if isinstance(parsed.get("missing_facts"), list):
                        result["missing_facts"] = [
                            str(item) for item in parsed["missing_facts"]
                        ]
            except Exception as exc:
                result["reason"] = f"independent judge failed; rule fallback: {exc}"
        return result

    def _token_coverage(self, claim: str, evidence: str) -> float:
        claim_tokens = [
            token for token in _TOKEN_RE.findall((claim or "").lower())
            if token not in _STOPWORDS
        ]
        if not claim_tokens:
            return 0.0
        evidence_tokens = set(_TOKEN_RE.findall((evidence or "").lower()))
        matched = sum(1 for token in claim_tokens if token in evidence_tokens)
        return matched / len(claim_tokens)

    def judge_claim(self, claim: str, evidence: str) -> dict:
        coverage = self._token_coverage(claim, evidence)
        if coverage >= 0.7:
            label = "supported"
        elif coverage >= 0.35:
            label = "qualified"
        else:
            label = "unsupported"
        result = {
            "label": label,
            "coverage": round(coverage, 4),
            "mode": "rules_only",
            "reason": "lexical evidence coverage",
        }
        if self._can_call():
            self.calls += 1
            try:
                parsed = self._complete_json(
                    "You are an independent claim-level faithfulness judge. Decide whether "
                    "the cited evidence supports the claim. Use supported when the evidence "
                    "entails the claim, qualified when it supports only part or needs a "
                    "qualification, and unsupported when it does not support the claim. "
                    "Return ONLY JSON: {\"label\": \"supported|qualified|unsupported\", "
                    "\"reason\": \"...\"}.",
                    f"Claim: {claim}\nEvidence:\n{evidence}\nReturn JSON now.",
                )
                if parsed and parsed.get("label") in {"supported", "qualified", "unsupported"}:
                    result.update({
                        "label": parsed["label"],
                        "mode": "independent",
                        "reason": str(parsed.get("reason") or ""),
                    })
            except Exception as exc:
                result["reason"] = f"independent judge failed; rule fallback: {exc}"
        return result


def split_claims(answer: str) -> list[str]:
    """Split an answer into auditable claims, keeping citation markers."""
    text = (answer or "").strip()
    if not text:
        return []
    pieces = re.split(r"(?<=[.!?。！？；;])\s+|\n+", text)
    claims = []
    for piece in pieces:
        piece = piece.strip(" \t-*")
        if len(piece) < 8:
            continue
        claims.append(piece)
    return claims or [text]


_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")


def split_claim_units(answer: str) -> list[str]:
    """Split an answer into context units that can share citation markers.

    Paragraphs keep their sentences together, but each markdown list item is
    its own unit. This prevents a source cited on one bullet from being
    attributed to every other claim in the answer.
    """
    text = (answer or "").strip()
    if not text:
        return []
    units: list[str] = []
    for block in re.split(r"\n\s*\n", text):
        current: list[str] = []
        for line in block.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if _LIST_ITEM_RE.match(line):
                if current:
                    units.append("\n".join(current))
                    current = []
                units.append(stripped)
            else:
                current.append(stripped)
        if current:
            units.append("\n".join(current))
    return [unit for unit in units if unit]


def split_claim_blocks(answer: str) -> list[dict]:
    """Return paragraph blocks with heading-level citation fallback markers.

    A section heading such as ``**Kickoff Sync** [1]`` legitimately covers the
    bullet list that follows. Those heading markers are kept separately so list
    items without markers can inherit them, while sibling list items cannot
    inherit each other's citations.
    """
    text = (answer or "").strip()
    if not text:
        return []
    blocks = []
    for block in re.split(r"\n\s*\n", text):
        units = split_claim_units(block)
        list_items = [bool(_LIST_ITEM_RE.match(unit)) for unit in units]
        heading_markers: list[int] = []
        for line in block.splitlines():
            if _LIST_ITEM_RE.match(line):
                continue
            for value in re.findall(r"\[(\d+)\]", line):
                marker = int(value)
                if marker not in heading_markers:
                    heading_markers.append(marker)
        blocks.append({
            "units": units,
            "list_items": list_items,
            "heading_markers": heading_markers,
        })
    return blocks
