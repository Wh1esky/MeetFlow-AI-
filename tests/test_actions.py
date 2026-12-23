import json
import subprocess

import app.action_center as action_center
from app.action_center import (
    ActionCandidate,
    MeetingImport,
    Project,
    ProjectMeeting,
    ProjectTask,
    _flatten_transcript,
    _transcript_metadata,
    extract_action_candidates,
)
from app.extensions import db
from app.models import Meeting, MeetingEvent
from app.tasks.process import process_transcript_meeting

TRANSCRIPT = "Ana: I will ship the report on Friday."
CANDIDATE = {
    "title": "Ship the report",
    "owner": "Ana",
    "deadline": "Friday",
    "evidence": "I will ship the report on Friday",
    "confidence": "high",
}


class FakeLLM:
    model = "fake-model"

    def __init__(self, candidates=None):
        self.candidates = candidates if candidates is not None else [CANDIDATE]

    def complete(self, system, user):
        return json.dumps(self.candidates)


def _fake_analysis(monkeypatch, candidates=None):
    """Replace both LLM calls with deterministic fakes."""
    client = FakeLLM(candidates)
    monkeypatch.setattr(action_center, "get_llm_client", lambda config: client)
    monkeypatch.setattr(action_center, "enqueue_transcript_analysis", lambda meeting: True)
    monkeypatch.setattr(
        action_center, "generate_minutes",
        lambda *args, **kwargs: "## Summary\n\nShip the report.",
    )
    return client


def _run_analysis(meeting_id):
    result = process_transcript_meeting.apply(args=[meeting_id]).result
    db.session.expire_all()
    return result


def _project(admin, name="Demo project"):
    project = Project(user_id=admin.id, name=name)
    db.session.add(project)
    db.session.commit()
    return project


def _meeting(admin, transcript=TRANSCRIPT, minutes="## Summary", status="completed"):
    meeting = Meeting(
        user_id=admin.id, title="Existing meeting", original_filename="meeting.txt",
        stored_filename="", status=status, transcript=transcript,
        minutes_of_meeting=minutes,
    )
    db.session.add(meeting)
    db.session.commit()
    return meeting


def _summaries():
    search = {
        "message": "success",
        "data": {"records": [{"meeting_id": "123", "record_file_id": "record-1"}]},
    }
    content = {
        "message": "success",
        "data": {
            "minutes": {
                "is_transcripts_complete": False,
                "no_permission_ranges": [{"start_time": "00:00", "end_time": "00:10"}],
                "paragraphs": [
                    {"pid": "1", "speaker": "Ana", "start_time": "04:55:22",
                     "text": "I will ship the report on Friday."},
                ],
            }
        },
    }
    return search, content


def test_flatten_transcript_handles_the_real_cli_shape():
    payload = {
        "message": "success",
        "data": {
            "minutes": {
                "is_transcripts_complete": False,
                "no_permission_ranges": [{"start_time": "00:00", "end_time": "00:10"}],
                "paragraphs": [
                    {"pid": "311", "speaker": "Ana", "start_time": "04:55:22",
                     "end_time": "04:56:18", "text": "We ship on Friday."},
                    {"pid": "312", "speaker": "Ben", "start_time": "04:56:20",
                     "end_time": "04:57:00", "text": "Sounds good."},
                ],
            }
        },
    }

    assert _flatten_transcript(payload) == (
        "[04:55:22] Ana We ship on Friday.\n[04:56:20] Ben Sounds good."
    )
    assert _transcript_metadata(payload) == {
        "paragraph_count": 2,
        "complete": False,
        "no_permission_ranges": [{"start_time": "00:00", "end_time": "00:10"}],
    }


def test_flatten_transcript_accepts_millisecond_timestamps():
    payload = {"data": {"paragraphs": [
        {"speaker": "Ana", "start_time": 125000, "text": "hello"},
    ]}}

    assert _flatten_transcript(payload) == "[02:05] Ana hello"


def test_extract_action_candidates_keeps_bad_evidence_as_needs_evidence():
    class Client:
        def complete(self, system, user):
            return json.dumps([
                {"title": "Ship it", "owner": "Ana", "deadline": "",
                 "evidence": "I will ship it", "confidence": 0.95},
                {"title": "No evidence", "owner": "", "deadline": "",
                 "evidence": "not in the transcript", "confidence": "high"},
                {"title": "Low confidence", "owner": "", "deadline": "",
                 "evidence": "I will ship it", "confidence": 0.2},
            ])

    items = extract_action_candidates(Client(), "Ana: I will ship it.", "minutes")

    assert [item["title"] for item in items] == ["Ship it", "No evidence", "Low confidence"]
    assert [item["confidence"] for item in items] == ["high", "high", "low"]
    assert [item["status"] for item in items] == ["pending", "needs_evidence", "pending"]


def test_import_text_transcript_is_persisted_before_background_analysis(signed_in, monkeypatch):
    _fake_analysis(monkeypatch)

    response = signed_in.post(
        "/actions/import",
        data={"title": "Weekly sync", "transcript": TRANSCRIPT},
    )

    assert response.status_code == 302
    meeting = db.session.query(Meeting).one()
    assert response.headers["Location"].endswith(f"/actions/meeting/{meeting.id}")
    assert meeting.status == "queued"
    assert meeting.transcript == TRANSCRIPT
    assert meeting.minutes_of_meeting is None
    assert any(event.message == "Imported transcript for action planning" for event in meeting.events)
    assert db.session.query(ActionCandidate).count() == 0

    result = _run_analysis(meeting.id)
    assert result["status"] == "completed"
    meeting = db.session.get(Meeting, meeting.id)
    assert meeting.status == "completed"
    assert meeting.minutes_of_meeting.startswith("## Summary")
    candidate = db.session.query(ActionCandidate).one()
    assert candidate.title == "Ship the report"
    assert candidate.owner == "Ana"
    assert candidate.evidence in meeting.transcript
    assert candidate.status == "pending"


def test_cli_import_uses_utf8_and_keeps_the_incomplete_warning(signed_in, monkeypatch):
    _fake_analysis(monkeypatch)
    search, content = _summaries()
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        assert kwargs["text"] is True
        assert kwargs["encoding"] == "utf-8"
        payload = content if "content" in command else search
        return subprocess.CompletedProcess(
            command, 0, stdout=json.dumps(payload, ensure_ascii=False), stderr=""
        )

    monkeypatch.setattr(action_center.subprocess, "run", fake_run)

    response = signed_in.post(
        "/actions/import",
        data={"title": "CLI meeting", "meeting_id": "123"},
    )

    assert response.status_code == 302
    assert len(calls) == 2
    meeting = db.session.query(Meeting).one()
    assert meeting.transcript == "[04:55:22] Ana I will ship the report on Friday."

    warning = db.session.query(MeetingEvent).filter_by(level="warning").one()
    assert "partial transcript" in warning.message

    review = signed_in.get(f"/actions/meeting/{meeting.id}")
    assert review.status_code == 200
    assert b"The source transcript may be incomplete" in review.data
    assert b"restricted time ranges were omitted" in review.data


def test_analysis_failure_keeps_the_transcript_and_can_be_retried(signed_in, monkeypatch):
    def broken_client(config):
        raise RuntimeError("No LLM base URL configured")

    _fake_analysis(monkeypatch)
    monkeypatch.setattr(action_center, "get_llm_client", broken_client)

    response = signed_in.post(
        "/actions/import",
        data={"title": "Broken", "transcript": TRANSCRIPT},
    )

    assert response.status_code == 302
    meeting = db.session.query(Meeting).one()
    assert meeting.status == "queued"
    assert meeting.transcript == TRANSCRIPT

    result = _run_analysis(meeting.id)
    assert result["status"] == "failed"
    db.session.expire_all()
    failed = db.session.get(Meeting, meeting.id)
    assert failed.status == "failed"
    assert failed.transcript == TRANSCRIPT
    assert "No LLM base URL configured" in failed.error_message
    assert db.session.query(Meeting).count() == 1

    monkeypatch.setattr(action_center, "get_llm_client", lambda config: FakeLLM())
    retry = signed_in.post(f"/actions/meeting/{meeting.id}/retry")
    assert retry.status_code == 302
    db.session.expire_all()
    assert db.session.get(Meeting, meeting.id).status == "queued"

    result = _run_analysis(meeting.id)
    assert result["status"] == "completed"
    assert db.session.query(Meeting).count() == 1
    assert db.session.query(ActionCandidate).count() == 1


def test_confirming_a_candidate_creates_a_project_task(signed_in, monkeypatch):
    _fake_analysis(monkeypatch)
    signed_in.post("/actions/import", data={"title": "Weekly", "transcript": TRANSCRIPT})
    meeting = db.session.query(Meeting).one()
    _run_analysis(meeting.id)
    candidate = db.session.query(ActionCandidate).one()

    project_response = signed_in.post("/actions/projects", data={"name": "Demo project"})
    assert project_response.status_code == 302
    project = db.session.query(Project).one()

    response = signed_in.post(
        f"/actions/candidate/{candidate.id}/confirm",
        data={"project_id": project.id, "duration_days": "3"},
    )

    assert response.status_code == 302
    task = db.session.query(ProjectTask).one()
    assert task.project_id == project.id
    assert task.title == "Ship the report"
    assert task.owner == "Ana"
    assert task.confirmed is True
    assert task.duration_days == 3
    assert task.evidence in TRANSCRIPT
    assert db.session.get(ActionCandidate, candidate.id).status == "accepted"
    link = db.session.query(ProjectMeeting).one()
    assert link.project_id == project.id
    assert link.meeting_id == meeting.id

    # A second confirmation must not create a second task.
    signed_in.post(
        f"/actions/candidate/{candidate.id}/confirm",
        data={"project_id": project.id, "duration_days": "3"},
    )
    assert db.session.query(ProjectTask).count() == 1

    signed_in.post(
        f"/actions/project/{project.id}/schedule",
        data={"project_start": "2026-01-02"},
    )
    page = signed_in.get(f"/actions/project/{project.id}")
    assert page.status_code == 200
    assert b"Ship the report" in page.data
    db.session.expire_all()
    scheduled = db.session.get(ProjectTask, task.id)
    assert scheduled.start_date is not None
    assert scheduled.due_date is not None


def test_project_list_rows_are_clickable_as_a_whole(signed_in, admin):
    project = Project(user_id=admin.id, name="Clickable project")
    db.session.add(project)
    db.session.commit()

    body = signed_in.get("/actions/").get_data(as_text=True)
    start = body.index('class="project-row"')
    end = body.index("</a>", start)
    anchor = body[start:end]

    assert "Clickable project" in anchor
    assert f"/actions/project/{project.id}" in anchor
    assert "tasks" in anchor
    assert "Open" in anchor


def test_action_extraction_prompt_asks_for_chinese_titles():
    captured = {}

    class Client:
        def complete(self, system, user):
            captured["system"] = system
            return "[]"

    extract_action_candidates(Client(), "张三：我来整理材料。", "minutes")

    assert "Simplified Chinese" in captured["system"]


def test_reimporting_the_same_transcript_reuses_the_meeting(signed_in, monkeypatch):
    _fake_analysis(monkeypatch)

    signed_in.post("/actions/import", data={"title": "First", "transcript": TRANSCRIPT})
    meeting = db.session.query(Meeting).one()
    response = signed_in.post(
        "/actions/import", data={"title": "Second", "transcript": TRANSCRIPT},
    )

    assert response.status_code == 302
    assert response.headers["Location"].endswith(f"/actions/meeting/{meeting.id}")
    assert db.session.query(Meeting).count() == 1
    assert db.session.query(MeetingImport).count() == 1

    signed_in.post(
        "/actions/import",
        data={"title": "Another", "transcript": "Ben: a different transcript."},
    )
    assert db.session.query(Meeting).count() == 2


def test_completed_meeting_can_extract_actions_from_its_review_page(
    signed_in, admin, monkeypatch,
):
    _fake_analysis(monkeypatch)
    meeting = _meeting(admin)

    detail = signed_in.get(f"/meetings/{meeting.id}").get_data(as_text=True)
    assert "Review actions" in detail
    review = signed_in.get(f"/actions/meeting/{meeting.id}").get_data(as_text=True)
    assert "Extract action items" in review

    response = signed_in.post(f"/actions/meeting/{meeting.id}/extract")
    assert response.status_code == 302
    candidate = db.session.query(ActionCandidate).one()
    assert candidate.status == "pending"
    assert candidate.evidence in TRANSCRIPT

    signed_in.post(f"/actions/meeting/{meeting.id}/extract")
    assert db.session.query(ActionCandidate).count() == 1


def test_needs_evidence_candidate_is_visible_but_cannot_be_confirmed(signed_in, admin):
    meeting = _meeting(admin)
    project = _project(admin)
    candidate = ActionCandidate(
        meeting_id=meeting.id, title="Unverified task", owner="Ana",
        evidence="not in the transcript", confidence="high",
        status="needs_evidence",
    )
    db.session.add(candidate)
    db.session.commit()

    body = signed_in.get(f"/actions/meeting/{meeting.id}").get_data(as_text=True)
    assert "Unverified task" in body
    assert "Needs evidence" in body

    response = signed_in.post(
        f"/actions/candidate/{candidate.id}/confirm",
        data={"project_id": project.id},
    )
    assert response.status_code == 302
    assert db.session.query(ProjectTask).count() == 0
    assert db.session.get(ActionCandidate, candidate.id).status == "needs_evidence"


def test_a_meeting_cannot_be_split_across_projects(signed_in, admin):
    meeting = _meeting(admin)
    first_project = _project(admin, "First")
    second_project = _project(admin, "Second")
    quote = "I will ship the report on Friday"
    first = ActionCandidate(
        meeting_id=meeting.id, title="First task", owner="Ana", evidence=quote,
        confidence="high", status="pending",
    )
    second = ActionCandidate(
        meeting_id=meeting.id, title="Second task", owner="Ana", evidence=quote,
        confidence="high", status="pending",
    )
    db.session.add_all([first, second])
    db.session.commit()

    signed_in.post(
        f"/actions/candidate/{first.id}/confirm",
        data={"project_id": first_project.id},
    )
    assert db.session.query(ProjectMeeting).one().project_id == first_project.id

    response = signed_in.post(
        f"/actions/candidate/{second.id}/confirm",
        data={"project_id": second_project.id},
    )

    assert response.status_code == 302
    assert db.session.query(ProjectTask).count() == 1
    assert db.session.get(ActionCandidate, second.id).status == "pending"
    with signed_in.session_transaction() as session:
        flashes = session.get("_flashes", [])
    assert any("another project" in message for _, message in flashes)


def test_deleting_a_meeting_with_a_project_task_is_blocked(signed_in, admin):
    meeting = _meeting(admin)
    project = _project(admin)
    task = ProjectTask(
        project_id=project.id, meeting_id=meeting.id, title="Linked task",
        evidence="I will ship the report on Friday", confirmed=True,
    )
    db.session.add(task)
    db.session.commit()

    response = signed_in.post(f"/meetings/{meeting.id}/delete")

    assert response.status_code == 302
    assert db.session.get(Meeting, meeting.id) is not None
    assert db.session.get(ProjectTask, task.id) is not None
    with signed_in.session_transaction() as session:
        flashes = session.get("_flashes", [])
    assert any("cannot be deleted" in message for _, message in flashes)


def test_project_page_names_the_source_meeting_for_each_task(signed_in, admin):
    project = _project(admin)
    meeting = _meeting(admin)
    task = ProjectTask(
        project_id=project.id, meeting_id=meeting.id, title="Sourced task",
        evidence="I will ship the report on Friday", confirmed=True,
    )
    db.session.add(task)
    db.session.commit()

    body = signed_in.get(f"/actions/project/{project.id}").get_data(as_text=True)

    assert "Source meeting" in body
    assert "Existing meeting" in body
    assert f"/meetings/{meeting.id}" in body
