"""Holdout lock/unseal workflow for the product wording holdout."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from eval.common import utc_stamp

DATA_DIR = Path(__file__).resolve().parent / "data" / "product"
HOLDOUT_FILE = DATA_DIR / "product_wording_holdout.jsonl"
LOCK_FILE = DATA_DIR / "holdout_lock.json"


def file_sha() -> str:
    return hashlib.sha256(HOLDOUT_FILE.read_bytes()).hexdigest()


def load_lock() -> dict | None:
    if not LOCK_FILE.exists():
        return None
    return json.loads(LOCK_FILE.read_text(encoding="utf-8"))


def _write_lock(lock: dict) -> None:
    LOCK_FILE.write_text(
        json.dumps(lock, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8", newline="\n",
    )


def lock(version: str = "holdout-v1", reason: str = "candidate freeze") -> dict:
    if not HOLDOUT_FILE.exists():
        raise FileNotFoundError(HOLDOUT_FILE)
    existing = load_lock()
    digest = file_sha()
    if existing and existing.get("sha256") != digest:
        raise RuntimeError("Holdout file changed since the existing lock; create a new version explicitly.")
    if existing and existing.get("status") == "locked":
        return existing
    payload = {
        "version": version,
        "sha256": digest,
        "status": "locked",
        "locked_at": utc_stamp(),
        "unsealed_at": None,
        "reason": reason,
        "history": (existing or {}).get("history", []),
    }
    _write_lock(payload)
    return payload


def unseal(reason: str, version: str) -> dict:
    current = load_lock()
    if current is None:
        raise RuntimeError("No holdout lock exists; run `python -m eval.holdout lock` first.")
    digest = file_sha()
    if current.get("sha256") != digest:
        raise RuntimeError("Holdout file hash does not match the lock; refusing to unseal.")
    current["history"] = list(current.get("history", [])) + [{
        "action": "unseal",
        "reason": reason,
        "version": version,
        "at": utc_stamp(),
    }]
    current["status"] = "unlocked"
    current["unsealed_at"] = utc_stamp()
    current["reason"] = reason
    _write_lock(current)
    return current


def verify() -> dict:
    current = load_lock()
    if current is None:
        return {
            "exists": False, "status": "unlocked",
            "hash_matches": True, "human_review_note": "No lock file; holdout is unsealed.",
        }
    digest = file_sha()
    return {
        "exists": True,
        "version": current.get("version"),
        "status": current.get("status"),
        "hash_matches": current.get("sha256") == digest,
        "locked": current.get("status") == "locked" and current.get("sha256") == digest,
    }


def ensure_holdout_unlocked() -> None:
    state = verify()
    if state.get("locked"):
        raise RuntimeError(
            "The wording holdout is locked. Freeze the candidate version, then run "
            "`python -m eval.holdout unseal --reason \"...\" --version \"...\"` before reading it."
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["lock", "unseal", "verify"])
    parser.add_argument("--version", default="holdout-v1")
    parser.add_argument("--reason", default="candidate freeze")
    args = parser.parse_args()
    if args.action == "lock":
        result = lock(args.version, args.reason)
    elif args.action == "unseal":
        result = unseal(args.reason, args.version)
    else:
        result = verify()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
