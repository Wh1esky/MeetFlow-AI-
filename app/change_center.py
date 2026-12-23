"""Compare a new meeting with a project's existing tasks.

Nothing here edits a task directly. Detection stores proposed changes in a
ChangeSet; a user accepts or rejects each item afterwards.
"""
import json
import re
from difflib import SequenceMatcher

from flask import Blueprint, abort, current_app, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required

from app import settings
from app.action_center import (
    ActionCandidate,
    ProjectTask,
    _confidence_label,
    _optional_date,
    _project,
    ensure_meeting_project,
)
from app.extensions import db
from app.models import Meeting, utcnow
from app.providers.llm import get_llm_client

changes_bp = Blueprint("changes", __name__, url_prefix="/changes")

MATCH_THRESHOLD = 0.8
ACTIVE_TASK_STATUSES = {"pending", "in_progress"}

CHANGE_LABELS = {
    "new": "New task",
    "duplicate": "Possible duplicate",
    "title_changed": "Title changed",
    "owner_changed": "Owner changed",
    "due_changed": "Deadline changed",
    "delayed": "Delayed",
    "completed": "Completed",
    "cancelled": "Cancelled",
}

CHANGE_CLASSES = {
    "new": "change-new",
    "duplicate": "change-dup",
    "title_changed": "change-update",
    "owner_changed": "change-update",
    "due_changed": "change-due",
    "delayed": "change-risk",
    "completed": "change-done",
    "cancelled": "change-cancel",
}

ALLOWED_TYPES = {
    "completed",
    "cancelled",
    "delayed",
    "due_changed",
    "owner_changed",
    "title_changed",
}

TYPE_ALIASES = {
    "complete": "completed",
    "completed": "completed",
    "done": "completed",
    "cancel": "cancelled",
    "cancelled": "cancelled",
    "canceled": "cancelled",
    "delay": "delayed",
    "delayed": "delayed",
    "due_changed": "due_changed",
    "deadline_changed": "due_changed",
    "due_date_changed": "due_changed",
    "owner": "owner_changed",
    "owner_change": "owner_changed",
    "owner_changed": "owner_changed",
    "title": "title_changed",
    "title_change": "title_changed",
    "title_changed": "title_changed",
}


class ChangeSet(db.Model):
    __tablename__ = "change_set"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    project_id = db.Column(
        db.Integer, db.ForeignKey("project.id", ondelete="CASCADE"), nullable=False, index=True
    )
    meeting_id = db.Column(
        db.Integer, db.ForeignKey("meetings.id", ondelete="SET NULL"), nullable=True, index=True
    )
    status = db.Column(db.String(16), nullable=False, default="pending")
    created_at = db.Column(db.DateTime, default=utcnow, index=True)

    project = db.relationship("Project", lazy="joined")
    meeting = db.relationship("Meeting", lazy="joined")
    changes = db.relationship(
        "TaskChange", back_populates="change_set", cascade="all, delete-orphan",
        order_by="TaskChange.id",
    )


class TaskChange(db.Model):
    __tablename__ = "task_change"

    id = db.Column(db.Integer, primary_key=True)
    change_set_id = db.Column(
        db.Integer, db.ForeignKey("change_set.id", ondelete="CASCADE"), nullable=False, index=True
    )
    change_type = db.Column(db.String(24), nullable=False)
    task_id = db.Column(
        db.Integer, db.ForeignKey("project_task.id", ondelete="SET NULL"), nullable=True, index=True
    )
    candidate_id = db.Column(
        db.Integer, db.ForeignKey("action_candidate.id", ondelete="SET NULL"), nullable=True, index=True
    )
    title = db.Column(db.String(240), nullable=False, default="")
    payload = db.Column(db.Text, nullable=False, default="{}")
    evidence = db.Column(db.Text, nullable=False, default="")
    confidence = db.Column(db.String(12), nullable=False, default="medium")
    status = db.Column(db.String(16), nullable=False, default="pending")
    dedupe_key = db.Column(db.String(320), nullable=False, default="", index=True)
    created_at = db.Column(db.DateTime, default=utcnow)
    decided_at = db.Column(db.DateTime)

    change_set = db.relationship("ChangeSet", back_populates="changes")
    task = db.relationship("ProjectTask", foreign_keys=[task_id], lazy="joined")
    candidate = db.relationship("ActionCandidate", foreign_keys=[candidate_id], lazy="joined")

    @property
    def data(self):
        try:
            value = json.loads(self.payload or "{}")
        except (TypeError, ValueError):
            return {}
        return value if isinstance(value, dict) else {}

    @property
    def type_label(self):
        return CHANGE_LABELS.get(self.change_type, self.change_type.replace("_", " ").title())

    @property
    def type_class(self):
        return CHANGE_CLASSES.get(self.change_type, "change-update")

    @property
    def field_label(self):
        return {
            "title_changed": "Title",
            "owner_changed": "Owner",
            "due_changed": "Deadline",
            "delayed": "Deadline",
        }.get(self.change_type, "")


def _meeting_or_404(meeting_id):
    meeting = db.session.get(Meeting, meeting_id) if meeting_id else None
    if meeting is None:
        abort(404)
    if meeting.user_id != current_user.id and not current_user.is_admin:
        abort(404)
    return meeting


def _change_set_or_404(change_set_id):
    change_set = db.session.get(ChangeSet, change_set_id)
    if change_set is None or change_set.project is None:
        abort(404)
    if change_set.project.user_id != current_user.id and not current_user.is_admin:
        abort(404)
    return change_set


def _change_or_404(change_id):
    change = db.session.get(TaskChange, change_id)
    if change is None or change.change_set is None:
        abort(404)
    project = change.change_set.project
    if project is None or (project.user_id != current_user.id and not current_user.is_admin):
        abort(404)
    return change


def _title_key(value):
    return re.sub(r"[\W_]+", "", (value or "").lower())


def _title_similarity(left, right):
    left_key, right_key = _title_key(left), _title_key(right)
    if not left_key or not right_key:
        return 0.0
    if left_key == right_key:
        return 1.0
    return SequenceMatcher(None, left_key, right_key).ratio()


def _candidate_changes(meeting, tasks, transcript):
    items = []
    candidates = ActionCandidate.query.filter_by(meeting_id=meeting.id, status="pending").all()
    for candidate in candidates:
        if not candidate.evidence or candidate.evidence not in (transcript or ""):
            continue
        best_task = None
        best_score = 0.0
        for task in tasks:
            score = _title_similarity(candidate.title, task.title)
            if score > best_score:
                best_task, best_score = task, score
        if best_task is not None and best_score >= MATCH_THRESHOLD:
            payload = {
                "candidate_title": candidate.title,
                "existing_title": best_task.title,
                "similarity": round(best_score, 2),
            }
            items.append({
                "change_type": "duplicate",
                "task_id": best_task.id,
                "candidate_id": candidate.id,
                "title": candidate.title,
                "payload": json.dumps(payload, ensure_ascii=False),
                "evidence": candidate.evidence,
                "confidence": candidate.confidence or "medium",
                "dedupe_key": f"duplicate:{candidate.id}:{best_task.id}",
            })
        else:
            payload = {
                "owner": candidate.owner or "",
                "deadline": candidate.deadline or "",
            }
            items.append({
                "change_type": "new",
                "task_id": None,
                "candidate_id": candidate.id,
                "title": candidate.title,
                "payload": json.dumps(payload, ensure_ascii=False),
                "evidence": candidate.evidence,
                "confidence": candidate.confidence or "medium",
                "dedupe_key": f"new:{candidate.id}",
            })
    return items


def _parse_change_json(raw):
    text = (raw or "").strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("["), text.rfind("]")
        if start == -1 or end <= start:
            raise ValueError("The LLM returned invalid JSON for task changes.")
        try:
            value = json.loads(text[start:end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError("The LLM returned invalid JSON for task changes.") from exc
    if isinstance(value, dict):
        value = value.get("changes") or value.get("items") or []
    if not isinstance(value, list):
        raise ValueError("The LLM did not return a JSON array of task changes.")
    return value


def llm_task_changes(client, tasks, minutes, transcript):
    """Ask the model for explicit updates to existing tasks and validate them."""
    if not tasks:
        return []
    task_lines = "\n".join(
        f"- task_id={task.id} | title={task.title} | owner={task.owner or '(unknown)'} | "
        f"deadline={task.deadline or '(none)'} | status={task.status}"
        for task in tasks
    )
    prompt = (
        "You are comparing a project plan with a follow-up meeting. Existing tasks are listed "
        "with stable task_id values. Report only explicit changes to these existing tasks:\n"
        "- completed: the task is finished\n"
        "- cancelled: the task is cancelled\n"
        "- delayed: the deadline moved later\n"
        "- due_changed: the deadline changed but is not clearly later\n"
        "- owner_changed: the owner changed\n"
        "- title_changed: the task's scope or title changed\n"
        "Rules: use only listed task_id values; evidence must be an exact substring copied from "
        "the transcript; fill new_title, new_owner and new_deadline only for the relevant type "
        "and use empty strings otherwise; confidence must be one of low, medium, high; do not "
        "report new tasks; do not infer changes from silence; use Simplified Chinese for any "
        "generated title, owner or deadline text; return [] if there are no changes. "
        "Return only a JSON array of objects with keys task_id, type, new_title, new_owner, "
        "new_deadline, evidence, confidence."
    )
    user_text = (
        "Existing tasks:\n" + task_lines +
        "\n\nNew meeting minutes:\n" + (minutes or "") +
        "\n\nNew meeting transcript:\n" + (transcript or "")
    )
    items = _parse_change_json(client.complete(prompt, user_text))

    tasks_by_id = {task.id: task for task in tasks}
    changes = []
    for item in items:
        if not isinstance(item, dict):
            continue
        try:
            task_id = int(item.get("task_id"))
        except (TypeError, ValueError):
            continue
        task = tasks_by_id.get(task_id)
        if task is None:
            continue
        change_type = TYPE_ALIASES.get(
            str(item.get("type") or "").strip().lower().replace(" ", "_").replace("-", "_")
        )
        if change_type not in ALLOWED_TYPES:
            continue
        evidence = str(item.get("evidence") or "").strip()
        evidence_ok = bool(evidence) and evidence in (transcript or "")
        new_title = str(item.get("new_title") or "").strip()[:240]
        new_owner = str(item.get("new_owner") or "").strip()[:120]
        new_deadline = str(item.get("new_deadline") or "").strip()[:120]

        if change_type == "completed" and task.status == "completed":
            continue
        if change_type == "cancelled" and task.status == "cancelled":
            continue
        if change_type == "owner_changed":
            if not new_owner or new_owner.casefold() == (task.owner or "").casefold():
                continue
            payload = {"old": task.owner or "", "new": new_owner}
            value = new_owner
        elif change_type == "title_changed":
            if not new_title or _title_key(new_title) == _title_key(task.title):
                continue
            payload = {"old": task.title, "new": new_title}
            value = new_title
        elif change_type in {"due_changed", "delayed"}:
            if not new_deadline or new_deadline.casefold() == (task.deadline or "").casefold():
                continue
            if not task.deadline and change_type == "delayed":
                change_type = "due_changed"
            payload = {"old": task.deadline or "", "new": new_deadline}
            value = new_deadline
        else:
            payload = {}
            value = ""
        changes.append({
            "change_type": change_type,
            "task_id": task.id,
            "candidate_id": None,
            "title": task.title,
            "payload": json.dumps(payload, ensure_ascii=False),
            "evidence": evidence,
            "confidence": _confidence_label(item.get("confidence")),
            "status": "pending" if evidence_ok else "needs_evidence",
            "dedupe_key": (
                f"{change_type}:{task.id}:{_title_key(value)}:"
                f"{'ok' if evidence_ok else 'needs_evidence'}"
            ),
        })
    return changes


def detect_and_store(project, meeting, client=None):
    """Create or extend a pending change set; return (change_set, added_count)."""
    transcript = meeting.transcript or ""
    tasks = [
        task for task in project.tasks
        if task.confirmed and task.status in ACTIVE_TASK_STATUSES
    ]
    items = _candidate_changes(meeting, tasks, transcript)
    if tasks:
        if client is None:
            client = get_llm_client(settings.snapshot())
        items.extend(llm_task_changes(
            client, tasks, meeting.minutes_of_meeting or "", transcript,
        ))

    existing_keys = {
        key for (key,) in (
            db.session.query(TaskChange.dedupe_key)
            .join(ChangeSet, TaskChange.change_set_id == ChangeSet.id)
            .filter(ChangeSet.project_id == project.id, ChangeSet.meeting_id == meeting.id)
            .all()
        )
    }
    new_items = []
    for item in items:
        if item["dedupe_key"] in existing_keys:
            continue
        existing_keys.add(item["dedupe_key"])
        new_items.append(item)
    if not new_items:
        return None, 0

    change_set = (
        ChangeSet.query.filter_by(
            project_id=project.id, meeting_id=meeting.id, status="pending",
        )
        .order_by(ChangeSet.id.desc())
        .first()
    )
    if change_set is None:
        change_set = ChangeSet(
            user_id=project.user_id, project_id=project.id, meeting_id=meeting.id,
        )
        db.session.add(change_set)
        db.session.flush()
    for item in new_items:
        db.session.add(TaskChange(change_set_id=change_set.id, **item))
    db.session.commit()
    return change_set, len(new_items)


def _refresh_change_set(change_set):
    pending = any(
        change.status in {"pending", "needs_evidence"}
        for change in change_set.changes
    )
    change_set.status = "pending" if pending else "resolved"


def _accept_new(change, duration_days, deadline_date=None):
    candidate = change.candidate
    if candidate is None:
        raise ValueError("The source action item no longer exists.")
    project_id = change.change_set.project_id
    meeting_id = change.change_set.meeting_id
    existing = (
        ProjectTask.query.filter_by(
            project_id=project_id, meeting_id=meeting_id,
            title=candidate.title, evidence=candidate.evidence,
        ).first()
        if candidate.status == "accepted" else None
    )
    if candidate.status == "pending":
        task = ProjectTask(
            project_id=project_id,
            meeting_id=meeting_id,
            title=candidate.title,
            owner=candidate.owner or None,
            deadline=(candidate.deadline or None),
            deadline_date=deadline_date,
            evidence=candidate.evidence,
            confirmed=True,
            duration_days=duration_days if duration_days and duration_days > 0 else None,
        )
        db.session.add(task)
        db.session.flush()
        candidate.status = "accepted"
        change.task_id = task.id
        return
    if candidate.status == "accepted":
        if existing is None:
            raise ValueError("This action item was already confirmed in another project.")
        change.task_id = existing.id
        return
    raise ValueError("This action item is no longer pending.")


def _accept_update(change, deadline_date=None):
    task = change.task
    if task is None:
        raise ValueError("The target task no longer exists.")
    payload = change.data
    if change.change_type == "title_changed":
        value = str(payload.get("new") or "").strip()
        if not value:
            raise ValueError("The proposed title is empty.")
        task.title = value[:240]
    elif change.change_type == "owner_changed":
        value = str(payload.get("new") or "").strip()
        if not value:
            raise ValueError("The proposed owner is empty.")
        task.owner = value[:120]
    elif change.change_type in {"due_changed", "delayed"}:
        value = str(payload.get("new") or "").strip()
        if not value:
            raise ValueError("The proposed deadline is empty.")
        task.deadline = value[:120]
        if deadline_date is not None:
            task.deadline_date = deadline_date
    elif change.change_type == "completed":
        task.status = "completed"
    elif change.change_type == "cancelled":
        task.status = "cancelled"
    else:
        raise ValueError("This change type cannot be applied.")


@changes_bp.route("/detect", methods=["POST"])
@login_required
def detect():
    project = _project(request.form.get("project_id", type=int))
    meeting = _meeting_or_404(request.form.get("meeting_id", type=int))
    if not (meeting.transcript or "").strip():
        flash("This meeting has no transcript to check for changes.", "error")
        return redirect(url_for("actions.review", meeting_id=meeting.id))
    try:
        ensure_meeting_project(project, meeting, current_user.id)
        db.session.commit()
    except ValueError as exc:
        db.session.rollback()
        flash(str(exc), "error")
        return redirect(url_for("actions.review", meeting_id=meeting.id))
    try:
        change_set, added = detect_and_store(project, meeting)
    except Exception as exc:
        current_app.logger.exception("Task change detection failed")
        flash(f"Could not detect task changes: {exc}", "error")
        return redirect(url_for("actions.review", meeting_id=meeting.id))
    if change_set is None:
        flash("No new task changes were found for that meeting and project.", "info")
        return redirect(url_for("actions.review", meeting_id=meeting.id))
    flash(f"Added {added} item(s) for review.", "success")
    return redirect(url_for("changes.detail", change_set_id=change_set.id))


@changes_bp.route("/<int:change_set_id>")
@login_required
def detail(change_set_id):
    change_set = _change_set_or_404(change_set_id)
    counts = {
        status: sum(1 for change in change_set.changes if change.status == status)
        for status in ("pending", "needs_evidence", "accepted", "rejected")
    }
    return render_template("changes/detail.html", change_set=change_set, counts=counts)


@changes_bp.route("/item/<int:change_id>/accept", methods=["POST"])
@login_required
def accept(change_id):
    change = _change_or_404(change_id)
    if change.status == "needs_evidence":
        flash(
            "This change has no verified transcript quote, so it cannot be applied. "
            "Reject it and add the change manually if it is real.",
            "error",
        )
        return redirect(url_for("changes.detail", change_set_id=change.change_set_id))
    if change.status != "pending":
        flash("That change has already been decided.", "info")
        return redirect(url_for("changes.detail", change_set_id=change.change_set_id))
    try:
        deadline_date = _optional_date(
            request.form.get("deadline_date"), "Deadline date",
        )
        if change.change_set.meeting is not None:
            ensure_meeting_project(
                change.change_set.project, change.change_set.meeting, current_user.id,
            )
        if change.change_type == "new":
            _accept_new(
                change, request.form.get("duration_days", type=int), deadline_date,
            )
        elif change.change_type == "duplicate":
            if change.candidate is None:
                raise ValueError("The source action item no longer exists.")
            if change.candidate.status != "pending":
                raise ValueError("This action item has already been decided.")
            change.candidate.status = "merged"
        else:
            _accept_update(change, deadline_date)
    except ValueError as exc:
        db.session.rollback()
        flash(str(exc), "error")
        return redirect(url_for("changes.detail", change_set_id=change.change_set_id))
    change.status = "accepted"
    change.decided_at = utcnow()
    _refresh_change_set(change.change_set)
    db.session.commit()
    flash("Change accepted.", "success")
    return redirect(url_for("changes.detail", change_set_id=change.change_set_id))


@changes_bp.route("/item/<int:change_id>/reject", methods=["POST"])
@login_required
def reject(change_id):
    change = _change_or_404(change_id)
    if change.status not in {"pending", "needs_evidence"}:
        flash("That change has already been decided.", "info")
        return redirect(url_for("changes.detail", change_set_id=change.change_set_id))
    if change.change_type == "new" and change.candidate is not None and change.candidate.status == "pending":
        change.candidate.status = "rejected"
    change.status = "rejected"
    change.decided_at = utcnow()
    _refresh_change_set(change.change_set)
    db.session.commit()
    flash("Change rejected. Historical tasks were not modified.", "info")
    return redirect(url_for("changes.detail", change_set_id=change.change_set_id))
