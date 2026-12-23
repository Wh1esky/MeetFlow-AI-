"""Lightweight claim-level evidence checks for Agent responses."""

from __future__ import annotations

import re
from dataclasses import dataclass


_CITATION_RE = re.compile(r"\[(\d+)\]")
_TOKEN_RE = re.compile(r"[a-z0-9_]{2,}|\d{4}-\d{1,2}-\d{1,2}|[\u4e00-\u9fff]+", re.I)
_STOPWORDS = {
    "the", "this", "that", "with", "from", "into", "what", "when", "where",
    "which", "does", "is", "are", "was", "were", "and", "for", "的", "是",
    "项目", "当前", "信息",
}


@dataclass(frozen=True)
class ClaimCheck:
    claim: str
    citations: list[int]
    status: str
    support_score: float
    reason: str = ""


def _tokens(text: str) -> set[str]:
    return {
        token.casefold()
        for token in _TOKEN_RE.findall(text or "")
        if token.casefold() not in _STOPWORDS
    }


def _split_claims(answer: str) -> list[str]:
    pieces = re.split(r"(?<=[.!?。！？])\s+|\n+|(?<=。)", (answer or "").strip())
    return [piece.strip() for piece in pieces if piece.strip()]


def verify_claim_citations(
    answer: str,
    citations: list[int],
    sources: list[dict],
) -> list[ClaimCheck]:
    """Check citation presence and lexical support without calling another model."""
    by_index = {
        int(source["index"]): source
        for source in sources
        if source.get("index") is not None
    }
    declared = list(dict.fromkeys(int(item) for item in citations if str(item).isdigit()))
    checks: list[ClaimCheck] = []
    for claim in _split_claims(answer):
        markers = [int(value) for value in _CITATION_RE.findall(claim)]
        selected = [by_index[number] for number in markers if number in by_index]
        if not markers:
            checks.append(ClaimCheck(claim, [], "missing_citation", 0.0, "No [index] marker."))
            continue
        if not selected:
            checks.append(ClaimCheck(claim, markers, "unsupported", 0.0, "Citation index is unavailable."))
            continue
        claim_tokens = _tokens(_CITATION_RE.sub("", claim))
        evidence_tokens = set()
        for source in selected:
            evidence_tokens |= _tokens(
                " ".join(str(source.get(key) or "") for key in ("title", "locator", "excerpt"))
            )
        score = len(claim_tokens & evidence_tokens) / len(claim_tokens) if claim_tokens else 0.0
        status = "supported" if score >= 0.2 else "unsupported"
        checks.append(ClaimCheck(
            claim, markers, status, round(score, 5),
            "Direct lexical overlap found." if status == "supported" else "No direct lexical overlap.",
        ))
    return checks
