"""Deterministic product-domain fixture shared by the product RAG/Agent evals.

The fixture is intentionally small enough to rebuild in an isolated evaluation
database, while covering files, meeting transcripts/minutes and project tasks.
Dataset files refer to stable source keys (``file:...``, ``meeting:...``) and
chunk indexes; the evaluator resolves them to real database IDs at run time.
"""
from __future__ import annotations

import hashlib
import json
from datetime import date

PROJECT_NAME = "Atlas Migration"

FILES: dict[str, dict] = {
    "project_charter": {
        "filename": "project_charter.md",
        "content": """# Atlas Migration Project Charter

Project Code: ATLAS-26
Sponsor: Maya Chen
Project Manager: Daniel Ortiz
Start Date: 2026-02-02
Target Cutover: 2026-06-15
Working Days: Monday to Friday
Approved Budget: $480,000
Contingency Reserve: 10 percent
Steering Committee: every second Thursday at 09:30
Primary Goal: migrate the billing platform to the cloud with zero unplanned downtime.
Scope Exclusions: payroll system, office network refresh, and hardware procurement.
Success Criteria: cutover completed by 2026-06-15 with fewer than 20 high-severity defects.
""",
    },
    "budget": {
        "filename": "budget.csv",
        "content": """Category,Planned,Actual,Owner
Software licences,120000,118500,Priya Nair
Vendor services,128000,128000,Daniel Ortiz
Internal training,36000,29000,Leo Martins
Support runbook,24000,25500,Grace Kim
Contingency reserve,48000,12000,Maya Chen
Infrastructure,124000,119000,Sofia Alvarez
Total,480000,432000,Daniel Ortiz
""",
    },
    "vendor_evaluation": {
        "filename": "vendor_evaluation.md",
        "content": """# Vendor Evaluation Summary

Evaluation Date: 2026-02-20
Vendors evaluated: Northwind Data, Contoso Cloud, Fabrikam Migrations
Weighted scores: Northwind Data 87, Contoso Cloud 81, Fabrikam Migrations 76
Selected vendor: Northwind Data
Backup vendor: Contoso Cloud
Contract value: $128,000
Credential deadline: 2026-03-15
Escalation contact: Northwind account manager Elena Park
Security review result: Northwind passed conditional review with two open findings.
""",
    },
    "launch_checklist": {
        "filename": "launch_checklist.md",
        "content": """# Launch Checklist

- Freeze code base | Owner: Daniel Ortiz | Due: 2026-05-01 | Status: complete
- Complete security review | Owner: Priya Nair | Due: 2026-03-20 | Status: in progress
- Load test billing API | Owner: Leo Martins | Due: 2026-04-10 | Status: pending
- Train finance team | Owner: Grace Kim | Due: 2026-04-24 | Status: pending
- Publish support runbook | Owner: Grace Kim | Due: 2026-05-08 | Status: pending
- Rehearse rollback | Owner: Daniel Ortiz | Due: 2026-05-15 | Status: pending
- Confirm vendor credentials | Owner: Daniel Ortiz | Due: 2026-03-15 | Status: blocked
- Validate invoice reconciliation | Owner: Priya Nair | Due: 2026-04-17 | Status: pending
- Approve go-live | Owner: Maya Chen | Due: 2026-06-01 | Status: pending
- Archive legacy reports | Owner: Sofia Alvarez | Due: 2026-06-05 | Status: pending
""",
    },
    "risk_register": {
        "filename": "risk_register.csv",
        "content": """Risk ID,Risk,Probability,Impact,Owner,Mitigation
R1,Vendor credentials arrive late,High,High,Daniel Ortiz,Weekly vendor escalation
R2,Billing API latency exceeds target,Medium,High,Leo Martins,Load test twice before cutover
R3,Finance team not trained in time,Medium,Medium,Grace Kim,Add two extra training sessions
R4,Legacy reports unavailable after cutover,Low,Medium,Sofia Alvarez,Archive reports before 2026-06-05
R5,Contingency exhausted,Low,High,Maya Chen,Monthly budget review
""",
    },
    "training_plan": {
        "filename": "training_plan.md",
        "content": """# Training Plan

Delivery: two live sessions and one recorded session for the finance team.
Session 1: 2026-04-21, 10:00, Finance operations, trainer Grace Kim.
Session 2: 2026-04-23, 14:00, Billing analysts, trainer Leo Martins.
Recorded session available from 2026-04-24.
Completion target: 95 percent of active finance users.
Knowledge check passing score: 80 percent.
Training room: Building B, Room 204 for live sessions.
""",
    },
    "support_runbook": {
        "filename": "support_runbook.md",
        "content": """# Support Runbook

Support window: Monday to Friday, 07:00 to 19:00 local time.
Primary pager: billing-oncall@example.invalid
Tier 1 target response: 15 minutes.
Tier 2 target response: 30 minutes.
Escalation path: Tier 1 to Tier 2 to the Atlas incident commander.
Incident commander: Daniel Ortiz.
Weekly maintenance window: Sunday 22:00 to 23:30.
Rollback decision owner: Maya Chen.
Post-incident review due within 3 business days.
""",
    },
    "qa_report": {
        "filename": "qa_report.md",
        "content": """# QA Readiness Report

Integrated test cases executed: 1,240
Passed: 1,205
Failed: 35
Critical defects open: 4
High-severity defects open: 11
Medium-severity defects open: 20
Test window: 2026-04-13 to 2026-05-08.
Performance target: 99.9 percent availability and p95 latency under 800 ms.
Measured p95 latency during rehearsal: 620 ms.
QA sign-off owner: Priya Nair.
""",
    },
    "migration_runbook": {
        "filename": "migration_runbook.md",
        "content": """# Migration Runbook

Migration phases: dry run, pilot migration, full migration, validation.
Dry run date: 2026-05-05.
Pilot migration date: 2026-05-19.
Full migration start: 2026-06-12 at 20:00.
Expected downtime: 90 minutes.
Rollback window: 4 hours after cutover.
Data freeze begins: 2026-06-10.
Cutover rehearsal owner: Daniel Ortiz.
Validation checklist owner: Leo Martins.
""",
    },
    "weekly_status": {
        "filename": "weekly_status.md",
        "content": """# Weekly Status Log

Week 1: charter approved; team onboarding completed.
Week 2: vendor shortlist reduced to three; Northwind Data selected on 2026-02-20.
Week 3: credential request submitted; no credentials received.
Week 4: code freeze checklist drafted; security review started.
Week 5: rehearsal environment ready; load testing delayed by two days.
Week 6: budget consumed 432000 of 480000; four critical defects remain open.
""",
    },
}

MEETINGS: dict[str, dict] = {
    "kickoff": {
        "title": "Kickoff Sync",
        "transcript": """Daniel Ortiz: The charter was approved on 2026-02-02.
Maya Chen: The steering committee will meet every second Thursday.
Priya Nair: The finance training budget is $36,000.
Daniel Ortiz: Northwind Data needs to deliver credentials by 2026-03-15.
Grace Kim: I will draft the support runbook by 2026-03-27.
""",
        "minutes": """# Kickoff Sync Notes

- Approved start date is 2026-02-02.
- Steering committee meets every second Thursday.
- Northwind credentials are due by 2026-03-15.
- Grace Kim owns the support runbook draft.
""",
    },
    "vendor_sync": {
        "title": "Vendor Sync",
        "transcript": """Daniel Ortiz: Northwind has not delivered credentials yet.
Elena Park: The credentials will be sent by 2026-03-18.
Leo Martins: Load testing can start only after credentials arrive.
Maya Chen: If credentials arrive after 2026-03-18, escalate to me.
""",
        "minutes": """# Vendor Sync Notes

- Northwind credentials are expected by 2026-03-18.
- Load testing is waiting on credentials.
- Escalation owner is Maya Chen.
- Current vendor contact is Elena Park.
""",
    },
    "budget_review": {
        "title": "Budget Review",
        "transcript": """Priya Nair: Planned budget is $480,000.
Maya Chen: Actual spending is $432,000.
Priya Nair: Training spent $29,000 instead of $36,000.
Daniel Ortiz: Contingency reserve spent is $12,000.
""",
        "minutes": """# Budget Review Notes

- Approved budget remains $480,000.
- Actual spending is $432,000.
- Training underspend is $7,000.
- Contingency used is $12,000.
""",
    },
    "launch_readiness": {
        "title": "Launch Readiness",
        "transcript": """Maya Chen: Cutover is still planned for 2026-06-15.
Leo Martins: Rollback rehearsal is scheduled for 2026-05-15.
Grace Kim: Support runbook publication is due 2026-05-08.
Priya Nair: QA sign-off requires fewer than 20 high-severity defects.
""",
        "minutes": """# Launch Readiness Notes

- Cutover target is 2026-06-15.
- Rollback rehearsal is 2026-05-15.
- Support runbook is due 2026-05-08.
- QA sign-off threshold is fewer than 20 high-severity defects.
""",
    },
}

TASKS: dict[str, dict] = {
    "launch_plan": {"title": "Launch plan", "owner": "Alice", "status": "pending", "duration_days": 2,
                    "start_date": date(2026, 1, 5), "due_date": date(2026, 1, 6), "confirmed": True},
    "budget_review": {"title": "Budget review", "owner": "Bob", "status": "pending", "duration_days": 2,
                      "deadline_date": date(2026, 1, 9), "confirmed": True},
    "beta_signups": {"title": "Beta signups", "owner": "Alice", "status": "in_progress", "duration_days": 3,
                     "confirmed": True},
    "vendor_credentials": {"title": "Confirm vendor credentials", "owner": "Daniel Ortiz", "status": "pending",
                           "duration_days": 1, "deadline_date": date(2026, 3, 15), "confirmed": True},
    "load_test": {"title": "Load test billing API", "owner": "Leo Martins", "status": "pending",
                  "duration_days": 3, "deadline_date": date(2026, 4, 10), "confirmed": True},
    "finance_training": {"title": "Train finance team", "owner": "Grace Kim", "status": "pending",
                         "duration_days": 2, "deadline_date": date(2026, 4, 24), "confirmed": True},
    "rollback_rehearsal": {"title": "Rehearse rollback", "owner": "Daniel Ortiz", "status": "pending",
                           "duration_days": 1, "deadline_date": date(2026, 5, 15), "confirmed": True},
    "security_review": {"title": "Complete security review", "owner": "Priya Nair", "status": "in_progress",
                        "duration_days": 4, "deadline_date": date(2026, 3, 20), "confirmed": True},
    "migrate_test_db": {"title": "Migrate test database", "owner": "Sofia Alvarez", "status": "pending",
                        "duration_days": 2, "deadline_date": date(2026, 4, 3), "confirmed": True},
    "publish_support_runbook": {"title": "Publish support runbook", "owner": "Grace Kim", "status": "pending",
                                "duration_days": 1, "deadline_date": date(2026, 5, 8), "confirmed": True},
    "approve_go_live": {"title": "Approve go-live", "owner": "Maya Chen", "status": "pending",
                        "duration_days": 1, "deadline_date": date(2026, 6, 1), "confirmed": True},
    "archive_reports": {"title": "Archive legacy reports", "owner": "Sofia Alvarez", "status": "pending",
                        "duration_days": 2, "deadline_date": date(2026, 6, 5), "confirmed": True},
}

# Sources that legitimately contain the same fact as the primary source. These
# are used for citation precision so an answer citing an equivalent meeting
# note or summary is not penalised as if it were an unrelated citation.
ACCEPTABLE_CITATIONS: dict[str, list[str]] = {
    "charter_start": [
        "file:project_charter", "meeting:kickoff:transcript",
        "meeting:kickoff:minutes", "project",
    ],
    "charter_cutover": [
        "file:project_charter", "meeting:launch_readiness:transcript",
        "meeting:launch_readiness:minutes",
    ],
    "charter_budget": [
        "file:project_charter", "file:budget",
        "meeting:budget_review:transcript", "meeting:budget_review:minutes",
    ],
    "budget_total_planned": [
        "file:budget", "file:project_charter",
        "meeting:budget_review:transcript", "meeting:budget_review:minutes",
    ],
    "budget_total_actual": [
        "file:budget", "file:weekly_status",
        "meeting:budget_review:transcript", "meeting:budget_review:minutes",
    ],
    "budget_training_actual": [
        "file:budget", "meeting:budget_review:transcript",
        "meeting:kickoff:transcript",
    ],
    "vendor_deadline": [
        "file:vendor_evaluation", "file:launch_checklist",
        "meeting:kickoff:transcript", "meeting:kickoff:minutes",
        "file:weekly_status",
    ],
    "vendor_selected": [
        "file:vendor_evaluation", "file:weekly_status",
    ],
    "training_completion": ["file:training_plan"],
    "support_commander": ["file:support_runbook"],
    "qa_high": ["file:qa_report"],
    "migration_full": ["file:migration_runbook"],
    "launch_minutes_cutover": [
        "meeting:launch_readiness:minutes", "meeting:launch_readiness:transcript",
        "file:project_charter",
    ],
    "launch_minutes_threshold": [
        "meeting:launch_readiness:minutes", "meeting:launch_readiness:transcript",
        "file:project_charter",
    ],
    "launch_transcript_runbook": [
        "meeting:launch_readiness:transcript", "meeting:launch_readiness:minutes",
        "file:launch_checklist", "file:support_runbook",
    ],
    "vendor_transcript_expected": [
        "meeting:vendor_sync:transcript", "meeting:vendor_sync:minutes",
    ],
    "budget_transcript_actual": [
        "meeting:budget_review:transcript", "meeting:budget_review:minutes",
        "file:budget",
    ],
    "budget_minutes_underspend": [
        "meeting:budget_review:minutes", "meeting:budget_review:transcript",
        "file:budget",
    ],
}


def _f(fid, source, evidence, topic, kind, answers, **kwargs):
    return {
        "id": fid, "source": source, "evidence": evidence, "topic": topic,
        "kind": kind, "answers": answers, **kwargs,
    }


FACTS: list[dict] = [
    # Project charter
    _f("charter_code", "file:project_charter", "Project Code: ATLAS-26", "the project code", "text", ["ATLAS-26"]),
    _f("charter_sponsor", "file:project_charter", "Sponsor: Maya Chen", "the project sponsor", "owner", ["Maya Chen"]),
    _f("charter_manager", "file:project_charter", "Project Manager: Daniel Ortiz", "the project manager", "owner", ["Daniel Ortiz"]),
    _f("charter_start", "file:project_charter", "Start Date: 2026-02-02", "the project start date", "date", ["2026-02-02"]),
    _f("charter_cutover", "file:project_charter", "Target Cutover: 2026-06-15", "the target cutover date", "date", ["2026-06-15"]),
    _f("charter_budget", "file:project_charter", "Approved Budget: $480,000", "the approved budget for Atlas Migration", "number", ["480000"]),
    _f("charter_contingency", "file:project_charter", "Contingency Reserve: 10 percent", "the contingency reserve percentage", "number", ["10 percent", "10%"]),
    _f("charter_committee", "file:project_charter", "Steering Committee: every second Thursday at 09:30", "the steering committee schedule", "text", ["every second Thursday", "09:30"]),
    _f("charter_goal", "file:project_charter", "Primary Goal: migrate the billing platform to the cloud with zero unplanned downtime.", "the primary project goal", "text", ["billing platform", "cloud", "zero unplanned downtime"]),
    _f("charter_exclusions", "file:project_charter", "Scope Exclusions: payroll system, office network refresh, and hardware procurement.", "the scope exclusions", "list", ["payroll system", "office network refresh", "hardware procurement"]),
    _f("charter_success", "file:project_charter", "Success Criteria: cutover completed by 2026-06-15 with fewer than 20 high-severity defects.", "the success criteria for the project", "text", ["fewer than 20 high-severity defects"]),
    # Budget
    _f("budget_total_planned", "file:budget", "Total,480000,432000,Daniel Ortiz", "the total planned budget", "number", ["480000"]),
    _f("budget_total_actual", "file:budget", "Total,480000,432000,Daniel Ortiz", "the total actual spending", "number", ["432000"]),
    _f("budget_software_planned", "file:budget", "Software licences,120000,118500,Priya Nair", "the planned spend on software licences", "number", ["120000"]),
    _f("budget_training_actual", "file:budget", "Internal training,36000,29000,Leo Martins", "the actual spend on internal training", "number", ["29000"]),
    _f("budget_support_actual", "file:budget", "Support runbook,24000,25500,Grace Kim", "the actual spend on the support runbook", "number", ["25500"]),
    _f("budget_contingency_actual", "file:budget", "Contingency reserve,48000,12000,Maya Chen", "the actual spend from the contingency reserve", "number", ["12000"]),
    _f("budget_infrastructure_planned", "file:budget", "Infrastructure,124000,119000,Sofia Alvarez", "the planned spend on infrastructure", "number", ["124000"]),
    _f("budget_vendor_owner", "file:budget", "Vendor services,128000,128000,Daniel Ortiz", "the budget owner for vendor services", "owner", ["Daniel Ortiz"]),
    _f("budget_training_owner", "file:budget", "Internal training,36000,29000,Leo Martins", "the budget owner for internal training", "owner", ["Leo Martins"]),
    _f("budget_support_owner", "file:budget", "Support runbook,24000,25500,Grace Kim", "the budget owner for the support runbook", "owner", ["Grace Kim"]),
    # Vendor evaluation
    _f("vendor_eval_date", "file:vendor_evaluation", "Evaluation Date: 2026-02-20", "the vendor evaluation date", "date", ["2026-02-20"]),
    _f("vendor_scores", "file:vendor_evaluation", "Weighted scores: Northwind Data 87, Contoso Cloud 81, Fabrikam Migrations 76", "the weighted scores of the three vendors", "list", ["Northwind Data 87", "Contoso Cloud 81", "Fabrikam Migrations 76"]),
    _f("vendor_selected", "file:vendor_evaluation", "Selected vendor: Northwind Data", "the selected migration vendor", "text", ["Northwind Data"]),
    _f("vendor_backup", "file:vendor_evaluation", "Backup vendor: Contoso Cloud", "the backup migration vendor", "text", ["Contoso Cloud"]),
    _f("vendor_contract", "file:vendor_evaluation", "Contract value: $128,000", "the vendor contract value", "number", ["128000"]),
    _f("vendor_deadline", "file:vendor_evaluation", "Credential deadline: 2026-03-15", "the vendor credential deadline", "date", ["2026-03-15"]),
    _f("vendor_contact", "file:vendor_evaluation", "Escalation contact: Northwind account manager Elena Park", "the vendor escalation contact", "owner", ["Elena Park"]),
    _f("vendor_security", "file:vendor_evaluation", "Security review result: Northwind passed conditional review with two open findings.", "the vendor security review result", "text", ["conditional review", "two open findings"]),
    # Checklist
    *[
        _f(f"checklist_{slug}_owner", "file:launch_checklist", line, f"the owner of {label}", "owner", [owner])
        for slug, label, owner, line in [
            ("freeze", "freezing the code base", "Daniel Ortiz", "- Freeze code base | Owner: Daniel Ortiz | Due: 2026-05-01 | Status: complete"),
            ("security", "completing the security review", "Priya Nair", "- Complete security review | Owner: Priya Nair | Due: 2026-03-20 | Status: in progress"),
            ("load_test", "load testing the billing API", "Leo Martins", "- Load test billing API | Owner: Leo Martins | Due: 2026-04-10 | Status: pending"),
            ("training", "training the finance team", "Grace Kim", "- Train finance team | Owner: Grace Kim | Due: 2026-04-24 | Status: pending"),
            ("runbook", "publishing the support runbook", "Grace Kim", "- Publish support runbook | Owner: Grace Kim | Due: 2026-05-08 | Status: pending"),
            ("rollback", "rehearsing rollback", "Daniel Ortiz", "- Rehearse rollback | Owner: Daniel Ortiz | Due: 2026-05-15 | Status: pending"),
            ("credentials", "confirming vendor credentials", "Daniel Ortiz", "- Confirm vendor credentials | Owner: Daniel Ortiz | Due: 2026-03-15 | Status: blocked"),
            ("invoice", "validating invoice reconciliation", "Priya Nair", "- Validate invoice reconciliation | Owner: Priya Nair | Due: 2026-04-17 | Status: pending"),
            ("golive", "approving go-live", "Maya Chen", "- Approve go-live | Owner: Maya Chen | Due: 2026-06-01 | Status: pending"),
            ("archive", "archiving legacy reports", "Sofia Alvarez", "- Archive legacy reports | Owner: Sofia Alvarez | Due: 2026-06-05 | Status: pending"),
        ]
    ],
    *[
        _f(f"checklist_{slug}_due", "file:launch_checklist", line, f"the due date for {label}", "date", [due])
        for slug, label, due, line in [
            ("freeze", "freezing the code base", "2026-05-01", "- Freeze code base | Owner: Daniel Ortiz | Due: 2026-05-01 | Status: complete"),
            ("security", "completing the security review", "2026-03-20", "- Complete security review | Owner: Priya Nair | Due: 2026-03-20 | Status: in progress"),
            ("load_test", "load testing the billing API", "2026-04-10", "- Load test billing API | Owner: Leo Martins | Due: 2026-04-10 | Status: pending"),
            ("training", "training the finance team", "2026-04-24", "- Train finance team | Owner: Grace Kim | Due: 2026-04-24 | Status: pending"),
            ("runbook", "publishing the support runbook", "2026-05-08", "- Publish support runbook | Owner: Grace Kim | Due: 2026-05-08 | Status: pending"),
            ("rollback", "rehearsing rollback", "2026-05-15", "- Rehearse rollback | Owner: Daniel Ortiz | Due: 2026-05-15 | Status: pending"),
            ("credentials", "confirming vendor credentials", "2026-03-15", "- Confirm vendor credentials | Owner: Daniel Ortiz | Due: 2026-03-15 | Status: blocked"),
            ("invoice", "validating invoice reconciliation", "2026-04-17", "- Validate invoice reconciliation | Owner: Priya Nair | Due: 2026-04-17 | Status: pending"),
            ("golive", "approving go-live", "2026-06-01", "- Approve go-live | Owner: Maya Chen | Due: 2026-06-01 | Status: pending"),
            ("archive", "archiving legacy reports", "2026-06-05", "- Archive legacy reports | Owner: Sofia Alvarez | Due: 2026-06-05 | Status: pending"),
        ]
    ],
    _f("checklist_credentials_status", "file:launch_checklist", "- Confirm vendor credentials | Owner: Daniel Ortiz | Due: 2026-03-15 | Status: blocked", "the status of confirming vendor credentials", "text", ["blocked"]),
    _f("checklist_freeze_status", "file:launch_checklist", "- Freeze code base | Owner: Daniel Ortiz | Due: 2026-05-01 | Status: complete", "the status of freezing the code base", "text", ["complete"]),
    # Risk register
    _f("risk_r1", "file:risk_register", "R1,Vendor credentials arrive late,High,High,Daniel Ortiz,Weekly vendor escalation", "the mitigation for risk R1 (vendor credentials arrive late)", "text", ["Weekly vendor escalation"]),
    _f("risk_r2", "file:risk_register", "R2,Billing API latency exceeds target,Medium,High,Leo Martins,Load test twice before cutover", "the mitigation for risk R2 (billing API latency)", "text", ["Load test twice before cutover"]),
    _f("risk_r3", "file:risk_register", "R3,Finance team not trained in time,Medium,Medium,Grace Kim,Add two extra training sessions", "the mitigation for risk R3 (finance training)", "text", ["Add two extra training sessions"]),
    _f("risk_r4", "file:risk_register", "R4,Legacy reports unavailable after cutover,Low,Medium,Sofia Alvarez,Archive reports before 2026-06-05", "the mitigation for risk R4 (legacy reports)", "text", ["Archive reports before 2026-06-05"]),
    _f("risk_r5", "file:risk_register", "R5,Contingency exhausted,Low,High,Maya Chen,Monthly budget review", "the mitigation for risk R5 (contingency exhausted)", "text", ["Monthly budget review"]),
    _f("risk_r1_owner", "file:risk_register", "R1,Vendor credentials arrive late,High,High,Daniel Ortiz,Weekly vendor escalation", "the owner of risk R1", "owner", ["Daniel Ortiz"]),
    # Training
    _f("training_session1_date", "file:training_plan", "Session 1: 2026-04-21, 10:00, Finance operations, trainer Grace Kim.", "Training Session 1", "date", ["2026-04-21"]),
    _f("training_session1_trainer", "file:training_plan", "Session 1: 2026-04-21, 10:00, Finance operations, trainer Grace Kim.", "the trainer for Training Session 1", "owner", ["Grace Kim"]),
    _f("training_session2_date", "file:training_plan", "Session 2: 2026-04-23, 14:00, Billing analysts, trainer Leo Martins.", "Training Session 2", "date", ["2026-04-23"]),
    _f("training_session2_trainer", "file:training_plan", "Session 2: 2026-04-23, 14:00, Billing analysts, trainer Leo Martins.", "the trainer for Training Session 2", "owner", ["Leo Martins"]),
    _f("training_recorded", "file:training_plan", "Recorded session available from 2026-04-24.", "the recorded training session availability date", "date", ["2026-04-24"]),
    _f("training_completion", "file:training_plan", "Completion target: 95 percent of active finance users.", "the training completion target", "number", ["95 percent", "95%"]),
    _f("training_pass", "file:training_plan", "Knowledge check passing score: 80 percent.", "the knowledge check passing score", "number", ["80 percent", "80%"]),
    _f("training_room", "file:training_plan", "Training room: Building B, Room 204 for live sessions.", "the training room", "text", ["Building B", "Room 204"]),
    # Support
    _f("support_window", "file:support_runbook", "Support window: Monday to Friday, 07:00 to 19:00 local time.", "the support window", "text", ["Monday to Friday", "07:00 to 19:00"]),
    _f("support_tier1", "file:support_runbook", "Tier 1 target response: 15 minutes.", "the Tier 1 target response time", "number", ["15 minutes"]),
    _f("support_tier2", "file:support_runbook", "Tier 2 target response: 30 minutes.", "the Tier 2 target response time", "number", ["30 minutes"]),
    _f("support_commander", "file:support_runbook", "Incident commander: Daniel Ortiz.", "the Atlas incident commander", "owner", ["Daniel Ortiz"]),
    _f("support_rollback_owner", "file:support_runbook", "Rollback decision owner: Maya Chen.", "the rollback decision owner", "owner", ["Maya Chen"]),
    _f("support_review", "file:support_runbook", "Post-incident review due within 3 business days.", "the post-incident review deadline", "number", ["3 business days"]),
    _f("support_pager", "file:support_runbook", "Primary pager: billing-oncall@example.invalid", "the primary support pager", "text", ["billing-oncall@example.invalid"]),
    _f("support_maintenance", "file:support_runbook", "Weekly maintenance window: Sunday 22:00 to 23:30.", "the weekly maintenance window", "text", ["Sunday", "22:00", "23:30"]),
    # QA
    _f("qa_executed", "file:qa_report", "Integrated test cases executed: 1,240", "the number of integrated test cases executed", "number", ["1240"]),
    _f("qa_passed", "file:qa_report", "Passed: 1,205", "the number of passed integrated test cases", "number", ["1205"]),
    _f("qa_failed", "file:qa_report", "Failed: 35", "the number of failed integrated test cases", "number", ["35"]),
    _f("qa_critical", "file:qa_report", "Critical defects open: 4", "the number of open critical defects", "number", ["4"]),
    _f("qa_high", "file:qa_report", "High-severity defects open: 11", "the number of open high-severity defects", "number", ["11"]),
    _f("qa_p95", "file:qa_report", "Measured p95 latency during rehearsal: 620 ms.", "the measured p95 latency during rehearsal", "number", ["620 ms"]),
    _f("qa_signoff", "file:qa_report", "QA sign-off owner: Priya Nair.", "the QA sign-off owner", "owner", ["Priya Nair"]),
    _f("qa_window", "file:qa_report", "Test window: 2026-04-13 to 2026-05-08.", "the test window", "date", ["2026-04-13", "2026-05-08"]),
    # Migration runbook
    _f("migration_dry_run", "file:migration_runbook", "Dry run date: 2026-05-05.", "the migration dry run date", "date", ["2026-05-05"]),
    _f("migration_pilot", "file:migration_runbook", "Pilot migration date: 2026-05-19.", "the pilot migration date", "date", ["2026-05-19"]),
    _f("migration_full", "file:migration_runbook", "Full migration start: 2026-06-12 at 20:00.", "the full migration start", "date", ["2026-06-12", "20:00"]),
    _f("migration_downtime", "file:migration_runbook", "Expected downtime: 90 minutes.", "the expected migration downtime", "number", ["90 minutes"]),
    _f("migration_rollback_window", "file:migration_runbook", "Rollback window: 4 hours after cutover.", "the rollback window", "number", ["4 hours"]),
    _f("migration_data_freeze", "file:migration_runbook", "Data freeze begins: 2026-06-10.", "the data freeze date", "date", ["2026-06-10"]),
    _f("migration_rehearsal_owner", "file:migration_runbook", "Cutover rehearsal owner: Daniel Ortiz.", "the cutover rehearsal owner", "owner", ["Daniel Ortiz"]),
    _f("migration_validation_owner", "file:migration_runbook", "Validation checklist owner: Leo Martins.", "the validation checklist owner", "owner", ["Leo Martins"]),
    _f("migration_phases", "file:migration_runbook", "Migration phases: dry run, pilot migration, full migration, validation.", "the migration phases", "list", ["dry run", "pilot migration", "full migration", "validation"]),
    # Weekly status
    _f("weekly_vendor", "file:weekly_status", "Week 2: vendor shortlist reduced to three; Northwind Data selected on 2026-02-20.", "the vendor selected in week 2", "text", ["Northwind Data"]),
    _f("weekly_credentials", "file:weekly_status", "Week 3: credential request submitted; no credentials received.", "the credential status in week 3", "text", ["no credentials received"]),
    _f("weekly_load_test", "file:weekly_status", "Week 5: rehearsal environment ready; load testing delayed by two days.", "the load testing delay in week 5", "text", ["delayed by two days"]),
    _f("weekly_budget", "file:weekly_status", "Week 6: budget consumed 432000 of 480000; four critical defects remain open.", "the budget consumed in week 6", "number", ["432000"]),
    _f("weekly_critical", "file:weekly_status", "Week 6: budget consumed 432000 of 480000; four critical defects remain open.", "the number of critical defects open in week 6", "number", ["4", "four"]),
    _f("weekly_security", "file:weekly_status", "Week 4: code freeze checklist drafted; security review started.", "the security review status in week 4", "text", ["started"]),
    # Meetings: transcript and minutes
    _f("kickoff_transcript_start", "meeting:kickoff:transcript", "Daniel Ortiz: The charter was approved on 2026-02-02.", "the charter approval date mentioned in the Kickoff Sync transcript", "date", ["2026-02-02"]),
    _f("kickoff_transcript_training", "meeting:kickoff:transcript", "Priya Nair: The finance training budget is $36,000.", "the finance training budget mentioned in the Kickoff Sync transcript", "number", ["36000"]),
    _f("kickoff_transcript_runbook", "meeting:kickoff:transcript", "Grace Kim: I will draft the support runbook by 2026-03-27.", "the support runbook draft date mentioned in the Kickoff Sync transcript", "date", ["2026-03-27"]),
    _f("kickoff_minutes_start", "meeting:kickoff:minutes", "- Approved start date is 2026-02-02.", "the approved start date in the Kickoff Sync notes", "date", ["2026-02-02"]),
    _f("kickoff_minutes_owner", "meeting:kickoff:minutes", "- Grace Kim owns the support runbook draft.", "the owner of the support runbook draft in the Kickoff Sync notes", "owner", ["Grace Kim"]),
    _f("vendor_transcript_expected", "meeting:vendor_sync:transcript", "Elena Park: The credentials will be sent by 2026-03-18.", "the expected credential date mentioned in the Vendor Sync transcript", "date", ["2026-03-18"]),
    _f("vendor_transcript_contact", "meeting:vendor_sync:transcript", "Daniel Ortiz: Northwind has not delivered credentials yet.", "the credential status mentioned in the Vendor Sync transcript", "text", ["not delivered"]),
    _f("vendor_minutes_owner", "meeting:vendor_sync:minutes", "- Escalation owner is Maya Chen.", "the escalation owner in the Vendor Sync notes", "owner", ["Maya Chen"]),
    _f("vendor_minutes_contact", "meeting:vendor_sync:minutes", "- Current vendor contact is Elena Park.", "the current vendor contact in the Vendor Sync notes", "owner", ["Elena Park"]),
    _f("budget_transcript_actual", "meeting:budget_review:transcript", "Maya Chen: Actual spending is $432,000.", "the actual spending mentioned in the Budget Review transcript", "number", ["432000"]),
    _f("budget_transcript_underspend", "meeting:budget_review:transcript", "Priya Nair: Training spent $29,000 instead of $36,000.", "the training underspend discussed in the Budget Review transcript", "number", ["7000"]),
    _f("budget_minutes_underspend", "meeting:budget_review:minutes", "- Training underspend is $7,000.", "the training underspend in the Budget Review notes", "number", ["7000"]),
    _f("budget_minutes_contingency", "meeting:budget_review:minutes", "- Contingency used is $12,000.", "the contingency used in the Budget Review notes", "number", ["12000"]),
    _f("launch_transcript_rollback", "meeting:launch_readiness:transcript", "Leo Martins: Rollback rehearsal is scheduled for 2026-05-15.", "the rollback rehearsal date mentioned in the Launch Readiness transcript", "date", ["2026-05-15"]),
    _f("launch_transcript_runbook", "meeting:launch_readiness:transcript", "Grace Kim: Support runbook publication is due 2026-05-08.", "the support runbook publication date mentioned in the Launch Readiness transcript", "date", ["2026-05-08"]),
    _f("launch_minutes_cutover", "meeting:launch_readiness:minutes", "- Cutover target is 2026-06-15.", "the cutover target in the Launch Readiness notes", "date", ["2026-06-15"]),
    _f("launch_minutes_threshold", "meeting:launch_readiness:minutes", "- QA sign-off threshold is fewer than 20 high-severity defects.", "the QA sign-off threshold in the Launch Readiness notes", "text", ["fewer than 20 high-severity defects"]),
]


def source_chunks(source_key: str) -> list[str]:
    from app.assistant.text_extract import chunk_source

    if source_key.startswith("file:"):
        key = source_key.split(":", 1)[1]
        text = FILES[key]["content"]
        return [chunk for chunk, _ in chunk_source("file", text)]
    if source_key.startswith("meeting:"):
        _, key, kind = source_key.split(":")
        source_type = "meeting_transcript" if kind == "transcript" else "meeting_minutes"
        text = MEETINGS[key]["transcript" if kind == "transcript" else "minutes"]
        return [chunk for chunk, _ in chunk_source(source_type, text)]
    raise ValueError(f"Unknown source key: {source_key}")


def chunk_index_for(source_key: str, evidence: str) -> list[int]:
    chunks = source_chunks(source_key)
    indexes = [
        index for index, text in enumerate(chunks)
        if evidence.strip() in (text or "")
    ]
    if not indexes:
        raise AssertionError(f"Evidence not found in {source_key}: {evidence!r}")
    return indexes


def chunks_containing(source_key: str, evidence: str) -> list[int]:
    return chunk_index_for(source_key, evidence)


def validate_facts() -> None:
    for fact in FACTS:
        if fact["source"].startswith(("file:", "meeting:")):
            chunk_index_for(fact["source"], fact["evidence"])


def fixture_hash() -> str:
    payload = {
        "files": FILES,
        "meetings": MEETINGS,
        "tasks": TASKS,
    }
    return hashlib.sha256(json.dumps(
        payload, ensure_ascii=False, sort_keys=True, default=str,
    ).encode("utf-8")).hexdigest()


def build_product_fixture(env, project_name: str | None = None) -> dict:
    """Create files, linked meetings and tasks in the isolated evaluation app."""
    from app.action_center import Project, ProjectMeeting, ProjectTask
    from app.assistant.indexing import (
        create_project_file, index_project_file, sync_project_meetings,
    )
    from app.assistant.models import KnowledgeChunk
    from app.extensions import db
    from app.models import Meeting

    with env.app.app_context():
        project = Project(
            user_id=env.user_id,
            name=project_name or PROJECT_NAME,
            start_date=date(2026, 2, 2),
            working_days="1,2,3,4,5",
        )
        db.session.add(project)
        db.session.flush()

        source_map: dict[str, dict] = {}
        for key, item in FILES.items():
            project_file = create_project_file(
                project, item["filename"], item["content"].encode("utf-8"), env.user_id,
            )
            index_project_file(project_file)
            db.session.refresh(project_file)
            source_map[f"file:{key}"] = {
                "source_type": "file",
                "source_id": project_file.id,
                "file_id": project_file.id,
                "title": item["filename"],
                "chunk_count": KnowledgeChunk.query.filter_by(file_id=project_file.id).count(),
            }

        for key, item in MEETINGS.items():
            meeting = Meeting(
                user_id=env.user_id,
                title=item["title"],
                original_filename=f"{key}.txt",
                stored_filename=f"eval-{key}.txt",
                status="completed",
                transcript=item["transcript"],
                minutes_of_meeting=item["minutes"],
            )
            db.session.add(meeting)
            db.session.flush()
            db.session.add(ProjectMeeting(
                project_id=project.id, meeting_id=meeting.id, confirmed_by_id=env.user_id,
            ))
            db.session.flush()
            source_map[f"meeting:{key}:transcript"] = {
                "source_type": "meeting_transcript",
                "source_id": meeting.id,
                "meeting_id": meeting.id,
                "title": item["title"],
                "chunk_count": KnowledgeChunk.query.filter_by(
                    meeting_id=meeting.id, source_type="meeting_transcript",
                ).count(),
            }
            source_map[f"meeting:{key}:minutes"] = {
                "source_type": "meeting_minutes",
                "source_id": meeting.id,
                "meeting_id": meeting.id,
                "title": item["title"],
                "chunk_count": KnowledgeChunk.query.filter_by(
                    meeting_id=meeting.id, source_type="meeting_minutes",
                ).count(),
            }

        task_ids = {}
        for key, item in TASKS.items():
            task = ProjectTask(
                project_id=project.id,
                title=item["title"],
                owner=item.get("owner"),
                status=item.get("status", "pending"),
                duration_days=item.get("duration_days"),
                start_date=item.get("start_date"),
                due_date=item.get("due_date"),
                deadline_date=item.get("deadline_date"),
                confirmed=item.get("confirmed", True),
                evidence=item.get("evidence", ""),
            )
            db.session.add(task)
            db.session.flush()
            task_ids[key] = task.id
            source_map[f"task:{key}"] = {
                "source_type": "task",
                "source_id": task.id,
                "task_id": task.id,
                "title": item["title"],
                "chunk_count": 0,
            }
        db.session.commit()
        sync_project_meetings(project)
        db.session.commit()
        for key, item in source_map.items():
            if item["source_type"] in {"meeting_transcript", "meeting_minutes"}:
                item["chunk_count"] = KnowledgeChunk.query.filter_by(
                    project_id=project.id,
                    source_type=item["source_type"],
                    source_id=item["source_id"],
                ).count()
        if KnowledgeChunk.query.filter_by(project_id=project.id).count() == 0:
            raise RuntimeError("Product fixture did not index any knowledge chunks.")
        return {
            "project_id": project.id,
            "source_map": source_map,
            "task_ids": task_ids,
            "project_name": project.name,
        }
