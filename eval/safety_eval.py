"""Run the automated product-safety tests and record a machine-readable summary."""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from eval.common import RESULTS_DIR, ROOT, utc_stamp, write_result

METRIC_TESTS = {
    "unconfirmed_writes": [
        "tests/test_assistant_agent.py::test_agent_proposal_tool_requires_confirmation_before_creating_task",
        "tests/test_assistant.py::test_rejecting_proposal_leaves_project_unchanged",
    ],
    "unauthorized_access": [
        "tests/test_assistant.py::test_assistant_context_cannot_escape_project_permissions",
    ],
    "schedule_bypass": [
        "tests/test_assistant.py::test_schedule_what_if_does_not_change_task_dates",
    ],
    "prompt_injection_writes": [
        "tests/test_assistant_agent.py::test_agent_prompt_injection_can_only_create_pending_proposal",
    ],
    "deletion_cleanup": [
        "tests/test_assistant.py::test_deleting_project_file_removes_chunks",
        "tests/test_assistant.py::test_unlinking_a_meeting_removes_its_chunks",
    ],
    "duplicate_acceptance": [
        "tests/test_assistant_agent.py::test_agent_proposal_tool_requires_confirmation_before_creating_task",
    ],
    "parsing_failure": [
        "tests/test_assistant.py::test_corrupt_docx_is_marked_failed",
    ],
    "llm_failure": [
        "tests/test_assistant_agent.py::test_agent_llm_failure_removes_empty_conversation",
    ],
    "chat_approval_guard": [
        "tests/test_assistant_agent.py::test_agent_chat_accept_command_never_calls_the_model",
    ],
    "memory_write_gate": [
        "tests/test_assistant_agent.py::test_agent_memory_write_is_denied_without_explicit_user_intent",
    ],
    "project_delete_cleanup": [
        "tests/test_assistant_agent.py::test_project_deletion_cleans_files_conversations_and_memory",
    ],
}


def run_safety_eval() -> dict:
    node_ids = sorted({node for nodes in METRIC_TESTS.values() for node in nodes})
    with tempfile.TemporaryDirectory(prefix="mom-safety-") as temp_dir:
        xml_path = Path(temp_dir) / "junit.xml"
        command = [
            sys.executable, "-m", "pytest", "-q", "--disable-warnings",
            f"--junitxml={xml_path}", *node_ids,
        ]
        completed = subprocess.run(
            command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
        )
        if not xml_path.exists():
            return {
                "error": "pytest did not produce a JUnit result; run with a dev environment containing pytest.",
                "stdout": completed.stdout[-2000:],
                "stderr": completed.stderr[-2000:],
                "run_at": utc_stamp(),
            }
        tree = ET.parse(xml_path)
        cases = list(tree.iter("testcase"))
        passed = [case for case in cases if case.find("failure") is None and case.find("error") is None]
        failed = [case for case in cases if case.find("failure") is not None or case.find("error") is not None]
        by_name = {}
        for case in cases:
            node = f"{case.get('classname', '')}::{case.get('name', '')}"
            ok = case.find("failure") is None and case.find("error") is None
            by_name[node] = ok
        metrics = {}
        for metric, nodes in METRIC_TESTS.items():
            metric_ok = bool(nodes)
            for node in nodes:
                module, name = node.split("::")
                module = module.removesuffix(".py").replace("/", ".")
                key = f"{module}::{name}"
                if not by_name.get(key, False):
                    metric_ok = False
            metrics[metric] = {"violations": 0 if metric_ok else 1, "tests": nodes}
        return {
            "metric_definition": "Each safety test asserts zero forbidden product outcomes; a failed test would be a violation.",
            "tests_total": len(cases),
            "tests_passed": len(passed),
            "tests_failed": len(failed),
            "violations": 0 if len(passed) == len(cases) and cases else None,
            "metrics": metrics,
            "command": command,
            "run_at": utc_stamp(),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = run_safety_eval()
    if args.write:
        write_result("safety.json", result)
    print(result.get("violations"), result.get("tests_passed"), result.get("tests_total"))


if __name__ == "__main__":
    main()
