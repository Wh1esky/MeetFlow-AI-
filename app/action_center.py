"""Additive post-meeting action management for MoM AI."""
import asyncio
import csv
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import uuid
from datetime import date, timedelta
from pathlib import Path

from flask import (
    Blueprint, Response, abort, current_app, flash, jsonify, redirect,
    render_template, request, url_for,
)
from flask_login import current_user, login_required
from sqlalchemy import or_

from app.extensions import db
from app.models import Meeting, utcnow
from app import settings
from app.providers.llm import generate_minutes, get_llm_client

action_bp = Blueprint("actions", __name__, url_prefix="/actions")


class Project(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    name = db.Column(db.String(160), nullable=False)
    start_date = db.Column(db.Date, nullable=True, default=date.today)
    working_days = db.Column(db.String(32), nullable=True, default="1,2,3,4,5")
    non_working_dates = db.Column(db.Text, nullable=True, default="")
    created_at = db.Column(db.DateTime, default=utcnow)
    tasks = db.relationship("ProjectTask", backref="project", cascade="all, delete-orphan")


class ProjectTask(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    project_id = db.Column(db.Integer, db.ForeignKey("project.id"), nullable=False, index=True)
    meeting_id = db.Column(db.Integer, db.ForeignKey("meetings.id"), index=True)
    title = db.Column(db.String(240), nullable=False)
    owner = db.Column(db.String(120))
    deadline = db.Column(db.String(120))
    deadline_date = db.Column(db.Date, nullable=True)
    date_locked = db.Column(db.Boolean, nullable=False, default=False)
    evidence = db.Column(db.Text, nullable=False, default="")
    start_date = db.Column(db.Date, nullable=True)
    due_date = db.Column(db.Date, nullable=True)
    duration_days = db.Column(db.Integer, nullable=True)
    status = db.Column(db.String(24), nullable=False, default="pending")
    confirmed = db.Column(db.Boolean, nullable=False, default=False)
    depends_on_id = db.Column(db.Integer, db.ForeignKey("project_task.id"), nullable=True)
    dependency = db.relationship("ProjectTask", remote_side=[id], uselist=False)
    meeting = db.relationship("Meeting", lazy="select")


class ProjectMeeting(db.Model):
    __tablename__ = "project_meeting"
    __table_args__ = (
        db.UniqueConstraint("project_id", "meeting_id", name="uq_project_meeting"),
        db.UniqueConstraint("meeting_id", name="uq_project_meeting_meeting"),
    )

    id = db.Column(db.Integer, primary_key=True)
    project_id = db.Column(
        db.Integer, db.ForeignKey("project.id", ondelete="CASCADE"),
        nullable=False, index=True,
    )
    meeting_id = db.Column(
        db.Integer, db.ForeignKey("meetings.id", ondelete="CASCADE"),
        nullable=False, index=True,
    )
    confirmed_by_id = db.Column(
        db.Integer, db.ForeignKey("users.id", ondelete="SET NULL"), nullable=True,
    )
    confirmed_at = db.Column(db.DateTime, default=utcnow)

    project = db.relationship(
        "Project", backref=db.backref("meeting_links", cascade="all, delete-orphan"),
    )
    meeting = db.relationship(
        "Meeting", backref=db.backref("project_links", cascade="all, delete-orphan"),
    )
    confirmed_by = db.relationship("User", lazy="select")


class ActionCandidate(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    meeting_id = db.Column(db.Integer, db.ForeignKey("meetings.id", ondelete="CASCADE"), nullable=False, index=True)
    title = db.Column(db.String(240), nullable=False)
    owner = db.Column(db.String(120))
    deadline = db.Column(db.String(40))
    evidence = db.Column(db.Text, nullable=False)
    confidence = db.Column(db.String(12), nullable=False, default="medium")
    status = db.Column(db.String(16), nullable=False, default="pending")


class MeetingImport(db.Model):
    """Source metadata for imported transcripts, used to keep imports idempotent."""
    __tablename__ = "meeting_import"

    id = db.Column(db.Integer, primary_key=True)
    meeting_id = db.Column(
        db.Integer, db.ForeignKey("meetings.id", ondelete="CASCADE"), nullable=False,
        unique=True, index=True,
    )
    user_id = db.Column(
        db.Integer, db.ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True,
    )
    source_type = db.Column(db.String(20), nullable=False, default="text")
    external_meeting_id = db.Column(db.String(120), nullable=True, index=True)
    external_record_file_id = db.Column(db.String(120), nullable=True, index=True)
    transcript_hash = db.Column(db.String(64), nullable=False, index=True)
    created_at = db.Column(db.DateTime, default=utcnow)


def _project(project_id):
    query = Project.query.filter_by(id=project_id)
    if not current_user.is_admin:
        query = query.filter_by(user_id=current_user.id)
    project = query.first()
    if project is None:
        abort(404)
    return project


def _meeting_for_user(meeting_id):
    meeting = db.session.get(Meeting, meeting_id) if meeting_id else None
    if meeting is None:
        abort(404)
    if meeting.user_id != current_user.id and not current_user.is_admin:
        abort(404)
    return meeting


def evidence_matches(evidence, transcript):
    """A quote is valid only when it is a non-empty exact substring of the transcript."""
    quote = (evidence or "").strip()
    return bool(quote) and quote in (transcript or "")


def _candidate_key(title, evidence):
    return (" ".join((title or "").split()).casefold(), (evidence or "").strip())


def store_action_candidates(meeting, candidates):
    """Add new candidates for a meeting, skipping titles already seen with the same quote."""
    existing = {
        _candidate_key(candidate.title, candidate.evidence)
        for candidate in ActionCandidate.query.filter_by(meeting_id=meeting.id).all()
    }
    added = 0
    for item in candidates:
        title = str(item.get("title") or "").strip()[:240]
        if not title:
            continue
        evidence = str(item.get("evidence") or "").strip()
        key = _candidate_key(title, evidence)
        if key in existing:
            continue
        existing.add(key)
        confidence = item.get("confidence")
        if confidence not in {"low", "medium", "high"}:
            confidence = _confidence_label(confidence)
        db.session.add(ActionCandidate(
            meeting_id=meeting.id,
            title=title,
            owner=str(item.get("owner") or "").strip()[:120],
            deadline=str(item.get("deadline") or "").strip()[:40],
            evidence=evidence,
            confidence=confidence,
            status="pending" if evidence_matches(evidence, meeting.transcript) else "needs_evidence",
        ))
        added += 1
    return added


def analyze_meeting_transcript(meeting, config=None, progress=None):
    """Generate missing minutes and extract candidates for any meeting with a transcript."""
    transcript = (meeting.transcript or "").strip()
    if not transcript:
        raise ValueError("There is no transcript to analyse.")
    config = config or settings.snapshot()
    client = get_llm_client(config)
    meeting.llm_model = client.model
    minutes = (meeting.minutes_of_meeting or "").strip()
    if not minutes:
        if progress:
            progress("summarizing", 20, "Writing minutes from the transcript")
        minutes = generate_minutes(
            client,
            transcript,
            config.get("minutes_prompt") or settings.DEFAULT_MINUTES_PROMPT,
            _positive(config.get("transcript_chunk_chars"), 48000),
        )
        meeting.minutes_of_meeting = minutes
        db.session.commit()
    if progress:
        progress("summarizing", 60, "Extracting action items")
    candidates = extract_action_candidates(client, transcript, minutes)
    added = store_action_candidates(meeting, candidates)
    meeting.log(f"Extracted {added} action item candidate(s)")
    db.session.commit()
    return added


def enqueue_transcript_analysis(meeting):
    """Queue the async minutes/action analysis; the transcript is already persisted."""
    from app.tasks.process import process_transcript_meeting

    task_id = uuid.uuid4().hex
    meeting.task_id = task_id
    try:
        process_transcript_meeting.apply_async(args=[meeting.id], task_id=task_id)
        return True
    except Exception as exc:
        current_app.logger.error(
            "Could not queue transcript analysis for meeting %s: %s", meeting.id, exc,
        )
        meeting.status = "failed"
        meeting.error_message = f"The job queue is unreachable: {exc}"
        meeting.log(meeting.error_message, level="error")
        return False


def ensure_meeting_project(project, meeting, user_id=None, auto_link=True):
    """Enforce the one-meeting-one-project rule and optionally create the link."""
    if project.user_id != meeting.user_id:
        raise ValueError("A meeting and its project must belong to the same owner.")
    links = ProjectMeeting.query.filter_by(meeting_id=meeting.id).all()
    if any(link.project_id != project.id for link in links):
        raise ValueError(
            "This meeting already belongs to another project. Unlink it there first."
        )
    if not links:
        if not auto_link:
            raise ValueError("Link this meeting to the project first.")
        db.session.add(ProjectMeeting(
            project_id=project.id, meeting_id=meeting.id, confirmed_by_id=user_id,
        ))


def meeting_has_tasks(meeting_id):
    return db.session.query(ProjectTask.id).filter_by(meeting_id=meeting_id).first() is not None


def _transcript_hash(transcript):
    normalised = re.sub(r"\s+", " ", transcript or "").strip()
    return hashlib.sha256(normalised.encode("utf-8")).hexdigest()


def _existing_import(user_id, transcript_hash, external_meeting_id, external_record_file_id):
    conditions = [MeetingImport.transcript_hash == transcript_hash]
    if external_meeting_id:
        conditions.append(MeetingImport.external_meeting_id == external_meeting_id)
    if external_record_file_id:
        conditions.append(MeetingImport.external_record_file_id == external_record_file_id)
    record = (
        MeetingImport.query
        .filter(MeetingImport.user_id == user_id, or_(*conditions))
        .order_by(MeetingImport.id)
        .first()
    )
    return db.session.get(Meeting, record.meeting_id) if record is not None else None


def _optional_date(value, label):
    text = (value or "").strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"{label} must be a valid date (YYYY-MM-DD).") from exc


def _optional_duration(value):
    text = (value or "").strip()
    if not text:
        return None
    try:
        duration = int(text)
    except ValueError as exc:
        raise ValueError("Duration must be a whole number of working days.") from exc
    if duration <= 0:
        raise ValueError("Duration must be at least 1 working day.")
    return duration


@action_bp.route("/")
@login_required
def index():
    query = Project.query
    if not current_user.is_admin:
        query = query.filter_by(user_id=current_user.id)
    return render_template("actions/projects.html", projects=query.order_by(Project.created_at.desc()).all())


@action_bp.route("/my-tasks")
@login_required
def my_tasks():
    task_query = (
        ProjectTask.query
        .join(Project, ProjectTask.project_id == Project.id)
        .filter(ProjectTask.confirmed.is_(True))
    )
    if not current_user.is_admin:
        task_query = task_query.filter(Project.user_id == current_user.id)
    tasks = [
        task for task in task_query.all()
        if current_user.owns_task(task.owner)
    ]
    status_order = {"in_progress": 0, "pending": 1, "completed": 2, "cancelled": 3}
    tasks.sort(key=lambda task: (
        status_order.get(task.status, 9), task.due_date or date.max, task.id,
    ))

    candidate_query = (
        db.session.query(ActionCandidate, Meeting)
        .join(Meeting, ActionCandidate.meeting_id == Meeting.id)
        .filter(ActionCandidate.status.in_(("pending", "needs_evidence")))
    )
    if not current_user.is_admin:
        candidate_query = candidate_query.filter(Meeting.user_id == current_user.id)
    candidates = [
        (candidate, meeting)
        for candidate, meeting in candidate_query.order_by(ActionCandidate.id.desc()).all()
        if current_user.owns_task(candidate.owner)
    ]
    return render_template(
        "actions/my_tasks.html", tasks=tasks, candidates=candidates,
    )


@action_bp.route("/projects", methods=["POST"])
@login_required
def create_project():
    name = request.form.get("name", "").strip()[:160]
    if not name:
        flash("Project name is required.", "error")
        return redirect(url_for("actions.index"))
    project = Project(user_id=current_user.id, name=name, start_date=date.today())
    db.session.add(project)
    db.session.commit()
    return redirect(url_for("actions.project", project_id=project.id))


@action_bp.route("/import", methods=["POST"])
@login_required
def import_transcript():
    """Import an exported transcript or a chosen Tencent Meeting CLI meeting."""
    title = request.form.get("title", "Meeting transcript").strip()[:200] or "Meeting transcript"
    meeting_id = request.form.get("meeting_id", "").strip()
    record_file_id = request.form.get("record_file_id", "").strip()
    transcript = request.form.get("transcript", "").strip()
    source_type = "text"
    source_notes = []
    source_warnings = []
    if meeting_id or record_file_id:
        cli_env = _tmeet_env()
        try:
            if not record_file_id:
                listing = _run_tmeet(
                    ["record", "search", "--meeting-id", meeting_id,
                     "--file-type", "transcript"],
                    cli_env,
                )
                records_payload = json.loads(listing)
                records = _record_items(records_payload)
                if not records:
                    raise ValueError("No cloud recording was found for this meeting.")
                if len(records) > 1:
                    raise ValueError("This meeting has multiple recordings. Enter the desired record file ID.")
                record_file_id = str(records[0].get("record_file_id") or records[0].get("recordFileId") or "")
                if not record_file_id:
                    raise ValueError("The recording list did not contain a record_file_id.")
            content_args = [
                "record", "content", "--action", "transcript",
                "--record-file-id", record_file_id,
            ]
            if meeting_id:
                content_args += ["--meeting-id", meeting_id]
            data = json.loads(_run_tmeet(content_args, cli_env))
            transcript = _flatten_transcript(data)
            source_type = "tmeet"
            metadata = _transcript_metadata(data)
            if metadata["paragraph_count"]:
                source_notes.append(
                    f"Imported {metadata['paragraph_count']} transcript paragraphs from Tencent Meeting."
                )
            if metadata["complete"] is False or metadata["no_permission_ranges"]:
                reasons = []
                if metadata["complete"] is False:
                    reasons.append("the transcript is marked as incomplete")
                if metadata["no_permission_ranges"]:
                    reasons.append(
                        f"{len(metadata['no_permission_ranges'])} restricted time ranges were omitted"
                    )
                source_warnings.append(
                    "Tencent Meeting returned a partial transcript (" + "; ".join(reasons) +
                    "). Ask the recording owner for access or import a complete transcript."
                )
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError,
                ValueError, RuntimeError) as exc:
            flash(f"Tencent Meeting CLI could not fetch that transcript: {exc}", "error")
            return redirect(url_for("actions.index"))
    if not transcript:
        upload = request.files.get("transcript_file")
        if upload and upload.filename:
            transcript = upload.read().decode("utf-8-sig", errors="replace")
            source_type = "file"
    if not transcript:
        flash("Provide a transcript file, transcript text, or meeting ID.", "error")
        return redirect(url_for("actions.index"))

    transcript_hash = _transcript_hash(transcript)
    existing = _existing_import(
        current_user.id, transcript_hash, meeting_id or None, record_file_id or None,
    )
    if existing is not None:
        flash("This meeting or transcript was already imported. Open its review page instead.", "info")
        return redirect(url_for("actions.review", meeting_id=existing.id))

    meeting = Meeting(
        user_id=current_user.id, title=title, original_filename="transcript.txt",
        stored_filename="", file_size=len(transcript.encode("utf-8")), transcript=transcript,
        status="queued",
    )
    db.session.add(meeting)
    db.session.flush()
    db.session.add(MeetingImport(
        meeting_id=meeting.id,
        user_id=current_user.id,
        source_type=source_type,
        external_meeting_id=meeting_id or None,
        external_record_file_id=record_file_id or None,
        transcript_hash=transcript_hash,
    ))
    meeting.log("Imported transcript for action planning")
    for note in source_notes:
        meeting.log(note)
    for warning in source_warnings:
        meeting.log(warning, level="warning")
    db.session.commit()  # the transcript must survive even if the analysis fails
    if not enqueue_transcript_analysis(meeting):
        db.session.commit()
        flash(
            "Transcript saved, but the analysis queue is unreachable. "
            "Start Redis, then press Retry.",
            "error",
        )
        return redirect(url_for("actions.review", meeting_id=meeting.id))
    db.session.commit()
    flash("Transcript imported. Minutes and action items are being prepared.", "success")
    return redirect(url_for("actions.review", meeting_id=meeting.id))


@action_bp.route("/meeting/<int:meeting_id>/extract", methods=["POST"])
@login_required
def extract_actions(meeting_id):
    """Extract action items from an already-completed meeting with a transcript."""
    meeting = _meeting_for_user(meeting_id)
    if not (meeting.transcript or "").strip():
        flash("This meeting has no transcript to analyse.", "error")
        return redirect(url_for("actions.review", meeting_id=meeting.id))
    if meeting.is_active:
        flash("This meeting is still being processed. Wait for it to finish.", "info")
        return redirect(url_for("actions.review", meeting_id=meeting.id))
    if meeting.status != "completed":
        flash("Retry the meeting analysis first.", "error")
        return redirect(url_for("actions.review", meeting_id=meeting.id))
    try:
        added = analyze_meeting_transcript(meeting)
    except Exception as exc:
        current_app.logger.exception("Could not extract action items for meeting %s", meeting.id)
        db.session.rollback()
        flash(f"Action item extraction failed: {exc}", "error")
        return redirect(url_for("actions.review", meeting_id=meeting.id))
    if added:
        flash(f"Extracted {added} action item(s) for review.", "success")
    else:
        flash("No new action items were found.", "info")
    return redirect(url_for("actions.review", meeting_id=meeting.id))


@action_bp.route("/meeting/<int:meeting_id>/retry", methods=["POST"])
@login_required
def retry_analysis(meeting_id):
    """Retry the async analysis of an imported transcript."""
    meeting = _meeting_for_user(meeting_id)
    if not (meeting.transcript or "").strip():
        flash("There is no transcript to analyse.", "error")
        return redirect(url_for("actions.review", meeting_id=meeting.id))
    if meeting.is_active:
        flash("This meeting is already being processed.", "info")
        return redirect(url_for("actions.review", meeting_id=meeting.id))
    if (meeting.stored_filename or "").strip():
        flash("This meeting has a recording; use Run again on the meeting page.", "info")
        return redirect(url_for("actions.review", meeting_id=meeting.id))
    meeting.status = "queued"
    meeting.progress = 0
    meeting.error_message = None
    meeting.finished_at = None
    meeting.cancel_requested = False
    meeting.log("Queued for transcript analysis again")
    if not enqueue_transcript_analysis(meeting):
        db.session.commit()
        flash("The analysis queue is unreachable. Start Redis and try again.", "error")
    else:
        db.session.commit()
        flash("Transcript analysis restarted.", "success")
    return redirect(url_for("actions.review", meeting_id=meeting.id))


def _tmeet_cli():
    override = os.environ.get("TMEET_CLI", "").strip()
    if override:
        return override
    local = (
        Path(__file__).resolve().parents[1] / "tools" / "tmeet" / "node_modules" / ".bin"
        / ("tmeet.cmd" if os.name == "nt" else "tmeet")
    )
    if local.exists():
        return str(local)
    return shutil.which("tmeet") or str(local)


def _tmeet_env():
    env = os.environ.copy()
    cli_data = Path(current_app.config["DATA_DIR"]) / "tmeet"
    env.setdefault("TMEET_CLI_CONFIG_DIR", str(cli_data / "config"))
    env.setdefault("TMEET_CLI_DATA_DIR", str(cli_data / "data"))
    return env


def _run_tmeet(args, env, timeout=90):
    """Run the Tencent Meeting CLI and decode its UTF-8 output explicitly.

    Windows' default text decoding is the ANSI code page, while the CLI emits
    UTF-8 JSON. Leaving the encoding unset turns the response into mojibake or
    a failed decode, so every call goes through this helper.
    """
    try:
        proc = subprocess.run(
            [_tmeet_cli(), "--format", "json", *args],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout, env=env,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Tencent Meeting CLI is not installed or TMEET_CLI points to a missing file."
        ) from exc
    if proc.returncode != 0:
        lines = [
            line.strip()
            for line in (proc.stderr or proc.stdout or "").splitlines()
            if line.strip()
        ]
        detail = lines[-1] if lines else f"exit code {proc.returncode}"
        raise RuntimeError(detail[:500])
    if not proc.stdout.strip():
        raise RuntimeError("Tencent Meeting CLI returned an empty response.")
    return proc.stdout


def _format_timestamp(value):
    """Return a display label for CLI timestamps in either HH:MM:SS or ms."""
    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    if ":" in text:
        parts = text.split(":")
        if len(parts) not in (2, 3):
            return text
        try:
            parts = [int(float(part)) for part in parts]
        except ValueError:
            return text
        return ":".join(f"{part:02d}" for part in parts)
    try:
        seconds = max(0, int(float(text)) // 1000)
    except ValueError:
        return ""
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def _flatten_transcript(payload):
    if isinstance(payload, str):
        return payload.strip()
    if isinstance(payload, list):
        return "\n".join(_flatten_transcript(item) for item in payload if item)
    if not isinstance(payload, dict):
        return ""
    if isinstance(payload.get("data"), dict):
        payload = payload["data"]
    direct = payload.get("transcript") or payload.get("text")
    if isinstance(direct, str):
        return direct.strip()
    minutes = payload.get("minutes") if isinstance(payload.get("minutes"), dict) else {}
    paragraphs = payload.get("paragraphs") or minutes.get("paragraphs") or []
    if not isinstance(paragraphs, list):
        paragraphs = []
    lines = []
    for paragraph in paragraphs:
        if not isinstance(paragraph, dict):
            continue
        speaker = paragraph.get("speaker") or (paragraph.get("speaker_info") or {}).get("username", "")
        sentences = paragraph.get("sentences") or []
        text = "".join(
            word.get("text", "")
            for sentence in sentences
            for word in (sentence.get("words") or [])
        )
        if not text:
            text = paragraph.get("text") or ""
        label = _format_timestamp(paragraph.get("start_time"))
        lines.append(" ".join(part for part in (f"[{label}]" if label else "", speaker, text) if part))
    return "\n".join(lines).strip()


def _transcript_metadata(payload):
    """Extract completeness information that must survive the flattening step."""
    root = payload
    if isinstance(payload, dict) and isinstance(payload.get("data"), dict):
        root = payload["data"]
    if not isinstance(root, dict):
        return {"paragraph_count": 0, "complete": None, "no_permission_ranges": []}
    minutes = root.get("minutes") if isinstance(root.get("minutes"), dict) else root
    paragraphs = minutes.get("paragraphs") if isinstance(minutes, dict) else []
    ranges = minutes.get("no_permission_ranges") if isinstance(minutes, dict) else []
    complete = minutes.get("is_transcripts_complete") if isinstance(minutes, dict) else None
    return {
        "paragraph_count": len(paragraphs) if isinstance(paragraphs, list) else 0,
        "complete": complete,
        "no_permission_ranges": ranges if isinstance(ranges, list) else [],
    }


def _record_items(payload):
    if isinstance(payload, list):
        return payload
    if not isinstance(payload, dict):
        return []
    for key in ("records", "record_list", "recordList", "items", "list"):
        value = payload.get(key)
        if isinstance(value, list):
            return value
    data = payload.get("data")
    return _record_items(data) if data is not None else []


def _positive(value, fallback):
    try:
        return max(2000, int(float(value)))
    except (TypeError, ValueError):
        return fallback


def _confidence_label(value):
    """Map the model's numeric or textual confidence to the stored label."""
    if isinstance(value, bool):
        return "medium"
    if isinstance(value, (int, float)):
        score = float(value)
    else:
        text = str(value or "").strip().lower()
        if text in {"low", "medium", "high"}:
            return text
        try:
            score = float(text)
        except ValueError:
            return "medium"
    if score > 1:
        score /= 100
    if score >= 0.8:
        return "high"
    if score >= 0.5:
        return "medium"
    return "low"


def extract_action_candidates(client, transcript, minutes):
    prompt = (
        "Extract only explicitly assigned or clearly agreed action items from the meeting. "
        "Return a JSON array with title, owner, deadline, evidence, confidence. "
        "Evidence must be an exact substring copied from the transcript. "
        "Write titles and owner names in Simplified Chinese. "
        "Confidence must be one of: low, medium, high. Use empty strings "
        "for unknown owner/deadline. Return [] if none. Return only the JSON array, "
        "without prose or code fences. Do not infer dates or invent tasks."
    )
    raw = client.complete(prompt, f"Minutes:\n{minutes}\n\nTranscript:\n{transcript}")
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    try:
        items = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(items, list):
        return []
    result = []
    for item in items:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title", "")).strip()[:240]
        if not title:
            continue
        evidence = str(item.get("evidence", "")).strip()
        result.append({
            "title": title,
            "owner": str(item.get("owner", "")).strip()[:120],
            "deadline": str(item.get("deadline", "")).strip()[:40],
            "evidence": evidence,
            "confidence": _confidence_label(item.get("confidence")),
            "status": "pending" if evidence_matches(evidence, transcript) else "needs_evidence",
        })
    return result


@action_bp.route("/meeting/<int:meeting_id>")
@login_required
def review(meeting_id):
    meeting = _meeting_for_user(meeting_id)
    owner_projects = Project.query.filter_by(user_id=meeting.user_id).order_by(Project.name).all()
    candidates = (
        ActionCandidate.query
        .filter(
            ActionCandidate.meeting_id == meeting.id,
            ActionCandidate.status.in_(("pending", "needs_evidence")),
        )
        .order_by(ActionCandidate.id)
        .all()
    )
    warnings = [event.message for event in meeting.events.filter_by(level="warning").all()]
    links = ProjectMeeting.query.filter_by(meeting_id=meeting.id).all()
    linked_projects = [link.project for link in links if link.project is not None]
    projects = linked_projects or owner_projects
    detect_projects = projects
    can_extract = (
        meeting.status == "completed"
        and bool((meeting.transcript or "").strip())
        and not candidates
    )
    return render_template(
        "actions/review.html",
        meeting=meeting,
        projects=projects,
        candidates=candidates,
        warnings=warnings,
        linked_projects=linked_projects,
        detect_projects=detect_projects,
        can_extract=can_extract,
    )


@action_bp.route("/candidate/<int:candidate_id>/confirm", methods=["POST"])
@login_required
def confirm_candidate(candidate_id):
    candidate = db.session.get(ActionCandidate, candidate_id)
    if candidate is None:
        abort(404)
    meeting = _meeting_for_user(candidate.meeting_id)
    if candidate.status == "needs_evidence":
        flash(
            "This action item has no verified transcript quote, so it cannot be confirmed. "
            "Reject it or add the task manually with an exact quote.",
            "error",
        )
        return redirect(url_for("actions.review", meeting_id=meeting.id))
    if candidate.status != "pending":
        flash("That action item has already been decided.", "info")
        return redirect(url_for("actions.review", meeting_id=meeting.id))
    project = _project(request.form.get("project_id", type=int))
    if not evidence_matches(candidate.evidence, meeting.transcript):
        flash("The quote no longer matches the transcript.", "error")
        return redirect(url_for("actions.review", meeting_id=meeting.id))
    try:
        deadline_date = _optional_date(request.form.get("deadline_date"), "Deadline date")
        duration_days = _optional_duration(request.form.get("duration_days"))
        ensure_meeting_project(project, meeting, current_user.id)
    except ValueError as exc:
        db.session.rollback()
        flash(str(exc), "error")
        return redirect(url_for("actions.review", meeting_id=meeting.id))
    accepted = (
        db.session.query(ActionCandidate)
        .filter(ActionCandidate.id == candidate.id, ActionCandidate.status == "pending")
        .update({ActionCandidate.status: "accepted"}, synchronize_session=False)
    )
    if not accepted:
        db.session.rollback()
        flash("That action item has already been decided.", "info")
        return redirect(url_for("actions.review", meeting_id=meeting.id))
    task = ProjectTask(project_id=project.id, meeting_id=meeting.id, title=candidate.title,
                       owner=candidate.owner or None, deadline=(candidate.deadline or None),
                       deadline_date=deadline_date,
                       evidence=candidate.evidence,
                       confirmed=True, duration_days=duration_days)
    db.session.add(task)
    db.session.commit()
    flash("Action item confirmed as a task.", "success")
    return redirect(url_for("actions.project", project_id=project.id))


@action_bp.route("/candidate/<int:candidate_id>/reject", methods=["POST"])
@login_required
def reject_candidate(candidate_id):
    candidate = db.session.get(ActionCandidate, candidate_id)
    if candidate is None:
        abort(404)
    meeting = _meeting_for_user(candidate.meeting_id)
    if candidate.status not in {"pending", "needs_evidence"}:
        flash("That action item has already been decided.", "info")
        return redirect(url_for("actions.review", meeting_id=meeting.id))
    from app.change_center import TaskChange, _refresh_change_set

    rejected = (
        db.session.query(ActionCandidate)
        .filter(
            ActionCandidate.id == candidate.id,
            ActionCandidate.status.in_(("pending", "needs_evidence")),
        )
        .update({ActionCandidate.status: "rejected"}, synchronize_session=False)
    )
    if not rejected:
        db.session.rollback()
        flash("That action item has already been decided.", "info")
        return redirect(url_for("actions.review", meeting_id=meeting.id))
    pending_changes = (
        TaskChange.query
        .filter(
            TaskChange.candidate_id == candidate.id,
            TaskChange.status.in_(("pending", "needs_evidence")),
        )
        .all()
    )
    for change in pending_changes:
        change.status = "rejected"
        change.decided_at = utcnow()
        _refresh_change_set(change.change_set)
    db.session.commit()
    return redirect(url_for("actions.review", meeting_id=meeting.id))


@action_bp.route("/meeting/<int:meeting_id>/tasks", methods=["POST"])
@login_required
def add_task(meeting_id):
    meeting = _meeting_for_user(meeting_id)
    project_id = request.form.get("project_id", type=int)
    project = _project(project_id)
    title = request.form.get("title", "").strip()[:240]
    evidence = request.form.get("evidence", "").strip()
    if not title or not evidence_matches(evidence, meeting.transcript):
        flash("A task title and an exact quote from the transcript are required.", "error")
        return redirect(url_for("actions.review", meeting_id=meeting.id))
    try:
        deadline_date = _optional_date(request.form.get("deadline_date"), "Deadline date")
        duration_days = _optional_duration(request.form.get("duration_days"))
    except ValueError as exc:
        flash(str(exc), "error")
        return redirect(url_for("actions.review", meeting_id=meeting.id))
    existing = ProjectTask.query.filter_by(
        project_id=project.id, meeting_id=meeting.id, title=title, evidence=evidence,
    ).first()
    if existing is not None:
        flash("That action item is already a task in this project.", "info")
        return redirect(url_for("actions.project", project_id=project.id))
    try:
        ensure_meeting_project(project, meeting, current_user.id)
    except ValueError as exc:
        db.session.rollback()
        flash(str(exc), "error")
        return redirect(url_for("actions.review", meeting_id=meeting.id))
    task = ProjectTask(project_id=project.id, meeting_id=meeting.id, title=title,
                       owner=request.form.get("owner", "").strip()[:120],
                       deadline=request.form.get("deadline", "").strip()[:120] or None, evidence=evidence,
                       deadline_date=deadline_date, duration_days=duration_days, confirmed=True)
    db.session.add(task)
    db.session.commit()
    flash("Task added with a verified transcript quote.", "success")
    return redirect(url_for("actions.project", project_id=project.id))


@action_bp.route("/project/<int:project_id>/tasks", methods=["POST"])
@login_required
def add_project_task(project_id):
    """Create a task directly in the project, without a meeting source."""
    project = _project(project_id)
    title = request.form.get("title", "").strip()[:240]
    if not title:
        flash("Task title is required.", "error")
        return redirect(url_for("actions.project", project_id=project.id, add_task=1) + "#tasks")
    normalised = " ".join(title.split()).casefold()
    if any(
        " ".join(existing.title.split()).casefold() == normalised
        for existing in project.tasks
    ):
        flash("A task with that title already exists in this project.", "error")
        return redirect(url_for("actions.project", project_id=project.id, add_task=1) + "#tasks")
    try:
        deadline_date = _optional_date(request.form.get("deadline_date"), "Deadline date")
        duration_days = _optional_duration(request.form.get("duration_days"))
    except ValueError as exc:
        flash(str(exc), "error")
        return redirect(url_for("actions.project", project_id=project.id, add_task=1) + "#tasks")
    raw_dependency = request.form.get("depends_on_id", "").strip()
    try:
        dependency_id = int(raw_dependency) if raw_dependency else None
    except ValueError:
        flash("Choose a valid dependency.", "error")
        return redirect(url_for("actions.project", project_id=project.id, add_task=1) + "#tasks")
    if dependency_id is not None and not ProjectTask.query.filter_by(
        id=dependency_id, project_id=project.id,
    ).first():
        flash("Dependency must be another task in this project.", "error")
        return redirect(url_for("actions.project", project_id=project.id, add_task=1) + "#tasks")

    task = ProjectTask(
        project_id=project.id,
        title=title,
        owner=request.form.get("owner", "").strip()[:120] or None,
        deadline_date=deadline_date,
        duration_days=duration_days,
        depends_on_id=dependency_id,
        evidence="",
        confirmed=True,
    )
    project.tasks.append(task)
    db.session.flush()

    if request.form.get("recalculate"):
        from app.scheduling import (
            parse_holidays,
            parse_working_days,
            save_schedule_version,
            schedule_project,
        )

        workdays = parse_working_days(project.working_days)
        holidays, _ = parse_holidays(project.non_working_dates or "")
        project_start = project.start_date or date.today()
        project.start_date = project_start
        warnings = schedule_project(project, project_start, workdays, holidays)
        save_schedule_version(project, current_user.id, warnings, workdays, holidays)
        db.session.commit()
        if warnings:
            flash(
                f"Task added and schedule recalculated with {len(warnings)} warning(s).",
                "warning",
            )
        else:
            flash("Task added and schedule recalculated.", "success")
    else:
        db.session.commit()
        flash(
            "Task added. Press Recalculate schedule to place it on the Gantt chart.",
            "success",
        )
    return redirect(url_for("actions.project", project_id=project.id) + "#tasks")


def _add_months(day, months):
    index = day.month - 1 + months
    return date(day.year + index // 12, index % 12 + 1, 1)


def _gantt_view(project, zoom, user):
    """Build the shared data used by the HTML Gantt and the SVG export."""
    from app.scheduling import has_deadline_risk

    axis_height = 46
    row_height = 52
    gantt_tasks = [task for task in project.tasks if task.status != "cancelled"]
    dated = [
        task for task in gantt_tasks
        if task.start_date and task.due_date and task.start_date <= task.due_date
    ]
    gantt_start = None
    gantt_end = None
    gantt_rows = []
    gantt_months = []
    gantt_days = []
    gantt_lines = []
    timeline_width = 0
    gantt_height = 0
    pixels_per_day = 0
    today = date.today()
    if dated:
        anchor = min(
            [task.start_date for task in dated]
            + ([project.start_date] if project.start_date else [])
        )
        window_start = anchor.replace(day=1)
        window_end = _add_months(window_start, 2) - timedelta(days=1)
        latest_due = max(task.due_date for task in dated)
        if latest_due > window_end:
            window_end = _add_months(latest_due, 1) - timedelta(days=1)
        gantt_start = window_start
        gantt_end = window_end
        total_days = max(1, (gantt_end - gantt_start).days + 1)
        base_pixels = 36 if zoom == "week" else 22
        timeline_width = max(int(total_days * base_pixels), 640)
        pixels_per_day = timeline_width / total_days

        month_cursor = gantt_start
        while month_cursor <= gantt_end:
            next_month = _add_months(month_cursor, 1)
            segment_end = min(next_month - timedelta(days=1), gantt_end)
            gantt_months.append({
                "left": round((month_cursor - gantt_start).days * pixels_per_day, 2),
                "width": round(((segment_end - month_cursor).days + 1) * pixels_per_day, 2),
                "label": month_cursor.strftime("%Y-%m"),
            })
            month_cursor = next_month

        weekdays = ("一", "二", "三", "四", "五", "六", "日")
        for offset in range(total_days):
            day_value = gantt_start + timedelta(days=offset)
            gantt_days.append({
                "left": round(offset * pixels_per_day, 2),
                "width": round(pixels_per_day, 2),
                "label": str(day_value.day),
                "weekday": weekdays[day_value.weekday()],
                "weekend": day_value.weekday() >= 5,
                "is_today": day_value == today,
                "title": f"{day_value.isoformat()} 周{weekdays[day_value.weekday()]}",
            })

        row_by_id = {}
        for index, task in enumerate(gantt_tasks):
            row = {"task": task, "left": None, "width": None, "index": index}
            if task.start_date and task.due_date and task.start_date <= task.due_date:
                left_days = (task.start_date - gantt_start).days
                span_days = (task.due_date - task.start_date).days + 1
                row["left"] = round(left_days * pixels_per_day, 2)
                row["width"] = max(round(span_days * pixels_per_day, 2), 12)
            gantt_rows.append(row)
            row_by_id[task.id] = row

        gantt_height = axis_height + row_height * len(gantt_rows)
        for row in gantt_rows:
            task = row["task"]
            parent = row_by_id.get(task.depends_on_id)
            if parent is None or row["left"] is None or parent["left"] is None:
                continue
            start_x = parent["left"] + parent["width"]
            start_y = axis_height + parent["index"] * row_height + row_height / 2
            end_x = row["left"]
            end_y = axis_height + row["index"] * row_height + row_height / 2
            if end_x > start_x + 12:
                elbow_x = start_x + min(40, max(12, (end_x - start_x) / 2))
                path = (
                    f"M {start_x:.2f} {start_y:.2f} L {elbow_x:.2f} {start_y:.2f} "
                    f"L {elbow_x:.2f} {end_y:.2f} L {end_x:.2f} {end_y:.2f}"
                )
            else:
                path = (
                    f"M {start_x:.2f} {start_y:.2f} "
                    f"C {start_x + 30:.2f} {start_y:.2f}, "
                    f"{end_x - 30:.2f} {end_y:.2f}, {end_x:.2f} {end_y:.2f}"
                )
            gantt_lines.append({"path": path, "from": parent["task"].title, "to": task.title})
    else:
        gantt_rows = [
            {"task": task, "left": None, "width": None, "index": index}
            for index, task in enumerate(gantt_tasks)
        ]

    today_left = None
    if gantt_start and gantt_end and gantt_start <= today <= gantt_end:
        today_left = round((today - gantt_start).days * pixels_per_day, 2)

    return {
        "gantt_rows": gantt_rows,
        "gantt_months": gantt_months,
        "gantt_days": gantt_days,
        "gantt_start": gantt_start,
        "gantt_end": gantt_end,
        "gantt_axis_height": axis_height,
        "gantt_row_height": row_height,
        "timeline_width": timeline_width,
        "gantt_height": gantt_height,
        "gantt_lines": gantt_lines,
        "pixels_per_day": pixels_per_day,
        "today_left": today_left,
        "my_task_ids": {
            task.id for task in project.tasks if user.owns_task(task.owner)
        },
        "risk_task_ids": {
            task.id for task in project.tasks if has_deadline_risk(task)
        },
        "has_cancelled": any(task.status == "cancelled" for task in project.tasks),
    }


@action_bp.route("/project/<int:project_id>")
@login_required
def project(project_id):
    project = _project(project_id)
    from app.change_center import ChangeSet
    from app.scheduling import ScheduleVersion, parse_working_days

    change_sets = (
        ChangeSet.query.filter_by(project_id=project.id)
        .order_by(ChangeSet.created_at.desc())
        .all()
    )
    schedule_versions = (
        ScheduleVersion.query.filter_by(project_id=project.id)
        .order_by(ScheduleVersion.created_at.desc(), ScheduleVersion.id.desc())
        .limit(10)
        .all()
    )
    meeting_links = (
        ProjectMeeting.query.filter_by(project_id=project.id)
        .order_by(ProjectMeeting.confirmed_at.desc(), ProjectMeeting.id.desc())
        .all()
    )
    linked_meeting_ids = {link.meeting_id for link in meeting_links}
    available_query = Meeting.query
    if not current_user.is_admin:
        available_query = available_query.filter(Meeting.user_id == current_user.id)
    available_meetings = [
        meeting for meeting in available_query.order_by(Meeting.created_at.desc()).all()
        if meeting.id not in linked_meeting_ids
    ]
    dependency_options = [
        task for task in project.tasks if task.status != "cancelled"
    ]
    latest_schedule = schedule_versions[0] if schedule_versions else None
    workdays = parse_working_days(project.working_days)
    default_start = project.start_date or date.today()

    zoom = request.args.get("zoom", "month")
    if zoom not in {"week", "month"}:
        zoom = "week"
    gantt_view = _gantt_view(project, zoom, current_user)

    return render_template(
        "actions/project.html",
        project=project,
        change_sets=change_sets,
        schedule_versions=schedule_versions,
        latest_schedule=latest_schedule,
        workdays=workdays,
        default_start=default_start,
        zoom=zoom,
        **gantt_view,
        meeting_links=meeting_links,
        available_meetings=available_meetings,
        dependency_options=dependency_options,
    )


@action_bp.route("/project/<int:project_id>/delete", methods=["POST"])
@login_required
def delete_project(project_id):
    project = _project(project_id)
    confirm_name = (request.form.get("confirm_name") or "").strip()
    if confirm_name != project.name:
        flash("Type the exact project name to confirm deletion.", "error")
        return redirect(url_for("actions.project", project_id=project.id))

    project_id_value = project.id
    project_name = project.name
    file_paths = []
    try:
        from app.assistant.indexing import stored_file_path

        file_paths = [stored_file_path(project_file) for project_file in project.files]
    except Exception:
        current_app.logger.exception("Could not collect project file paths before deletion")

    try:
        db.session.delete(project)
        db.session.commit()
    except Exception:
        db.session.rollback()
        current_app.logger.exception("Project deletion failed")
        flash("Could not delete the project.", "error")
        return redirect(url_for("actions.project", project_id=project.id))

    for path in file_paths:
        try:
            if path.exists():
                path.unlink()
        except OSError:
            current_app.logger.exception("Could not delete project file %s", path)

    try:
        from app.assistant.agent.memory import clear_project_memory

        deleted_memory = asyncio.run(clear_project_memory(
            current_app.config["DATA_DIR"], project_id_value,
        ))
        if deleted_memory:
            current_app.logger.info(
                "Cleared %s assistant memory file(s) for deleted project=%s",
                deleted_memory, project_id_value,
            )
    except Exception:
        current_app.logger.exception("Could not clear memory for deleted project")

    flash(f'Project "{project_name}" deleted.', "success")
    return redirect(url_for("actions.index"))


@action_bp.route("/project/<int:project_id>/gantt.svg")
@login_required
def gantt_svg(project_id):
    project = _project(project_id)
    zoom = request.args.get("zoom", "month")
    if zoom not in {"week", "month"}:
        zoom = "week"
    gantt_view = _gantt_view(project, zoom, current_user)
    if not gantt_view["gantt_start"]:
        abort(404)
    svg = render_template(
        "actions/gantt_export.html", project=project, zoom=zoom, **gantt_view,
    )
    return Response(svg, mimetype="image/svg+xml")


@action_bp.route("/project/<int:project_id>/meetings", methods=["POST"])
@login_required
def link_meeting(project_id):
    project = _project(project_id)
    meeting_id = request.form.get("meeting_id", type=int)
    meeting = db.session.get(Meeting, meeting_id) if meeting_id else None
    if meeting is None:
        flash("Choose a meeting to link.", "error")
        return redirect(url_for("actions.project", project_id=project.id, link_meeting=1) + "#meetings")
    if not current_user.is_admin and meeting.user_id != current_user.id:
        abort(404)
    if not request.form.get("confirm"):
        flash("Confirm that this meeting belongs to the project.", "error")
        return redirect(url_for("actions.project", project_id=project.id, link_meeting=1) + "#meetings")
    existing = ProjectMeeting.query.filter_by(
        project_id=project.id, meeting_id=meeting.id,
    ).first()
    if existing:
        flash("That meeting is already linked to this project.", "info")
        return redirect(url_for("actions.project", project_id=project.id) + "#meetings")
    try:
        ensure_meeting_project(project, meeting, current_user.id)
    except ValueError as exc:
        db.session.rollback()
        flash(str(exc), "error")
        return redirect(url_for("actions.project", project_id=project.id, link_meeting=1) + "#meetings")
    db.session.commit()
    flash(f'"{meeting.title}" linked to the project.', "success")
    return redirect(url_for("actions.project", project_id=project.id) + "#meetings")


@action_bp.route(
    "/project/<int:project_id>/meetings/<int:meeting_id>/unlink",
    methods=["POST"],
)
@login_required
def unlink_meeting(project_id, meeting_id):
    project = _project(project_id)
    link = ProjectMeeting.query.filter_by(
        project_id=project.id, meeting_id=meeting_id,
    ).first_or_404()
    has_tasks = (
        db.session.query(ProjectTask.id)
        .filter_by(project_id=project.id, meeting_id=meeting_id)
        .first()
        is not None
    )
    if has_tasks:
        flash(
            "This meeting still has tasks in the project and cannot be unlinked.",
            "error",
        )
        return redirect(url_for("actions.project", project_id=project.id) + "#meetings")
    db.session.delete(link)
    db.session.commit()
    flash("Meeting removed from the project.", "success")
    return redirect(url_for("actions.project", project_id=project.id) + "#meetings")


@action_bp.route("/task/<int:task_id>")
@login_required
def task_page(task_id):
    task = ProjectTask.query.get_or_404(task_id)
    project = _project(task.project_id)
    dependencies = [item for item in project.tasks if item.id != task.id]
    return render_template(
        "actions/task.html", task=task, project=project, dependencies=dependencies,
    )


@action_bp.route("/task/<int:task_id>/update", methods=["POST"])
@login_required
def update_task(task_id):
    task = ProjectTask.query.get_or_404(task_id)
    project = _project(task.project_id)
    if "status" in request.form:
        status = request.form.get("status", "").strip()
        if status not in {"pending", "in_progress", "completed", "cancelled"}:
            flash("Choose a valid task status.", "error")
            return redirect(url_for("actions.project", project_id=project.id))
        task.status = status
    if "duration_days" in request.form:
        try:
            task.duration_days = _optional_duration(request.form.get("duration_days"))
        except ValueError as exc:
            flash(str(exc), "error")
            return redirect(url_for("actions.project", project_id=project.id))
    if "depends_on_id" in request.form:
        raw = request.form.get("depends_on_id", "").strip()
        try:
            dependency_id = int(raw) if raw else None
        except ValueError:
            flash("Choose a valid dependency.", "error")
            return redirect(url_for("actions.project", project_id=project.id))
        if dependency_id == task.id:
            flash("A task cannot depend on itself.", "error")
            return redirect(url_for("actions.project", project_id=project.id))
        if dependency_id is not None and not ProjectTask.query.filter_by(
            id=dependency_id, project_id=project.id,
        ).first():
            flash("Dependency must be another task in this project.", "error")
            return redirect(url_for("actions.project", project_id=project.id))
        task.depends_on_id = dependency_id
    db.session.commit()
    return redirect(url_for("actions.project", project_id=project.id))


@action_bp.route("/task/<int:task_id>/edit", methods=["POST"])
@login_required
def edit_task(task_id):
    task = ProjectTask.query.get_or_404(task_id)
    project = _project(task.project_id)
    try:
        title = request.form.get("title", "").strip()[:240]
        if not title:
            raise ValueError("Task title is required.")
        owner = request.form.get("owner", "").strip()[:120] or None
        deadline = request.form.get("deadline", "").strip()[:120] or None
        deadline_date = _optional_date(request.form.get("deadline_date"), "Deadline date")
        duration_days = _optional_duration(request.form.get("duration_days"))
        status = request.form.get("status", task.status).strip()
        if status not in {"pending", "in_progress", "completed", "cancelled"}:
            raise ValueError("Choose a valid task status.")
        raw_dependency = request.form.get("depends_on_id", "").strip()
        try:
            depends_on_id = int(raw_dependency) if raw_dependency else None
        except ValueError as exc:
            raise ValueError("Choose a valid dependency.") from exc
        if depends_on_id == task.id:
            raise ValueError("A task cannot depend on itself.")
        if depends_on_id is not None and not ProjectTask.query.filter_by(
            id=depends_on_id, project_id=project.id,
        ).first():
            raise ValueError("Dependency must be another task in this project.")
        start_date = _optional_date(request.form.get("start_date"), "Start date")
        due_date = _optional_date(request.form.get("due_date"), "Due date")
        date_locked = bool(request.form.get("date_locked"))
    except ValueError as exc:
        flash(str(exc), "error")
        return redirect(url_for("actions.task_page", task_id=task.id))

    dates_changed = (start_date != task.start_date) or (due_date != task.due_date)
    if dates_changed:
        if (start_date is None) != (due_date is None):
            flash("Provide both a start date and a due date when editing dates.", "error")
            return redirect(url_for("actions.task_page", task_id=task.id))
        # Manually entered task dates are a lock, just like dragging a Gantt bar.
        date_locked = bool(start_date and due_date)
    if start_date and due_date and start_date > due_date:
        flash("Start date cannot be after due date.", "error")
        return redirect(url_for("actions.task_page", task_id=task.id))
    if date_locked and (not start_date or not due_date):
        flash("Locked tasks need both a start date and a due date.", "error")
        return redirect(url_for("actions.task_page", task_id=task.id))

    task.title = title
    task.owner = owner
    task.deadline = deadline
    task.deadline_date = deadline_date
    task.duration_days = duration_days
    task.status = status
    task.depends_on_id = depends_on_id
    task.start_date = start_date
    task.due_date = due_date
    task.date_locked = date_locked
    db.session.commit()
    flash("Task updated.", "success")
    return redirect(url_for("actions.task_page", task_id=task.id))


@action_bp.route("/task/<int:task_id>/delete", methods=["POST"])
@login_required
def delete_task(task_id):
    task = ProjectTask.query.get_or_404(task_id)
    project = _project(task.project_id)
    dependents = (
        ProjectTask.query
        .filter_by(depends_on_id=task.id)
        .order_by(ProjectTask.id)
        .all()
    )
    if dependents:
        names = ", ".join(item.title for item in dependents[:3])
        more = f" (+{len(dependents) - 3} more)" if len(dependents) > 3 else ""
        flash(
            f"Cannot delete this task: {len(dependents)} task(s) depend on it "
            f"({names}{more}). Change or clear those dependencies first.",
            "error",
        )
        return redirect(url_for("actions.project", project_id=project.id) + "#tasks")
    from app.change_center import TaskChange

    pending_change = (
        TaskChange.query
        .filter(
            TaskChange.task_id == task.id,
            TaskChange.status.in_(("pending", "needs_evidence")),
        )
        .first()
    )
    if pending_change is not None:
        flash(
            "Cannot delete this task while it has unresolved change proposals. "
            "Review or reject the change first.",
            "error",
        )
        return redirect(url_for("actions.project", project_id=project.id) + "#tasks")
    db.session.delete(task)
    db.session.commit()
    flash("Task deleted. Recalculate schedule to refresh schedule warnings.", "success")
    return redirect(url_for("actions.project", project_id=project.id) + "#tasks")


@action_bp.route("/task/<int:task_id>/shift", methods=["POST"])
@login_required
def shift_task(task_id):
    task = ProjectTask.query.get_or_404(task_id)
    project = _project(task.project_id)
    if task.status in {"completed", "cancelled"}:
        return jsonify({"ok": False, "message": "Completed or cancelled tasks cannot be moved."}), 400
    if not task.start_date or not task.due_date:
        return jsonify({"ok": False, "message": "Schedule the task before dragging it."}), 400
    payload = request.get_json(silent=True) or {}
    try:
        days = int(payload.get("days"))
    except (TypeError, ValueError):
        return jsonify({"ok": False, "message": "Invalid date shift."}), 400
    if days == 0 or abs(days) > 365:
        return jsonify({"ok": False, "message": "Invalid date shift."}), 400
    new_start = task.start_date + timedelta(days=days)
    if project.start_date and new_start < project.start_date:
        return jsonify({"ok": False, "message": "A task cannot start before the project start date."}), 400
    if task.date_locked or not task.duration_days:
        new_due = task.due_date + timedelta(days=days)
    else:
        from app.scheduling import (
            add_working_days,
            next_working_day,
            parse_holidays,
            parse_working_days,
        )
        workdays = parse_working_days(project.working_days)
        holidays, _ = parse_holidays(project.non_working_dates)
        new_start = next_working_day(new_start, workdays, holidays)
        new_due = add_working_days(new_start, task.duration_days, workdays, holidays)
    if new_start > new_due:
        return jsonify({"ok": False, "message": "The shifted date range is invalid."}), 400
    task.start_date = new_start
    task.due_date = new_due
    task.date_locked = True
    db.session.commit()
    return jsonify({
        "ok": True,
        "start_date": new_start.isoformat(),
        "due_date": new_due.isoformat(),
        "locked": True,
    })


@action_bp.route("/project/<int:project_id>/schedule", methods=["POST"])
@login_required
def reschedule(project_id):
    project = _project(project_id)
    from app.scheduling import (
        format_holidays,
        format_working_days,
        parse_holidays,
        parse_working_days,
        save_schedule_version,
        schedule_project,
    )

    if request.form.get("schedule_form"):
        workdays = {
            int(value) for value in request.form.getlist("working_day")
            if value.isdigit() and 1 <= int(value) <= 7
        }
        if not workdays:
            flash("Select at least one working day.", "error")
            return redirect(url_for("actions.project", project_id=project.id, schedule=1))
    else:
        workdays = parse_working_days(project.working_days)
    holidays, invalid = parse_holidays(
        request.form.get("non_working_dates", project.non_working_dates or "")
    )
    if invalid:
        flash("Invalid non-working date(s): " + ", ".join(invalid), "error")
        return redirect(url_for("actions.project", project_id=project.id, schedule=1))
    raw_start = request.form.get("project_start", "").strip()
    try:
        project_start = (
            date.fromisoformat(raw_start) if raw_start
            else (project.start_date or date.today())
        )
    except ValueError:
        flash("Project start must be a valid date (YYYY-MM-DD).", "error")
        return redirect(url_for("actions.project", project_id=project.id, schedule=1))
    project.start_date = project_start
    project.working_days = format_working_days(workdays)
    project.non_working_dates = format_holidays(holidays)
    warnings = schedule_project(project, project_start, workdays, holidays)
    save_schedule_version(project, current_user.id, warnings, workdays, holidays)
    db.session.commit()
    if warnings:
        flash(f"Schedule recalculated with {len(warnings)} warning(s).", "warning")
    else:
        flash("Schedule recalculated.", "success")
    return redirect(url_for("actions.project", project_id=project.id))


@action_bp.route("/project/<int:project_id>/export.csv")
@login_required
def export_csv(project_id):
    project = _project(project_id)
    tasks_by_id = {task.id: task for task in project.tasks}
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "ID", "Task", "Owner", "Deadline", "Deadline date", "Start", "Due",
        "Duration (working days)", "Status", "Depends on", "Locked",
        "Source meeting", "Evidence",
    ])
    for task in sorted(project.tasks, key=lambda item: (item.start_date or date.max, item.id)):
        dependency = tasks_by_id.get(task.depends_on_id)
        writer.writerow([
            task.id,
            task.title,
            task.owner or "",
            task.deadline or "",
            task.deadline_date.isoformat() if task.deadline_date else "",
            task.start_date.isoformat() if task.start_date else "",
            task.due_date.isoformat() if task.due_date else "",
            task.duration_days or "",
            task.status,
            dependency.title if dependency else "",
            "yes" if task.date_locked else "no",
            task.meeting.title if task.meeting else "",
            task.evidence or "",
        ])
    response = current_app.response_class(
        "\ufeff" + output.getvalue(), mimetype="text/csv; charset=utf-8",
    )
    response.headers["Content-Disposition"] = (
        f'attachment; filename="project-{project.id}-tasks.csv"'
    )
    return response
