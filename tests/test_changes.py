import json

import app.change_center as change_center
from app.action_center import ActionCandidate, Project, ProjectMeeting, ProjectTask
from app.change_center import ChangeSet, TaskChange
from app.extensions import db
from app.models import Meeting


class FakeChangeLLM:
    model = "fake-model"

    def __init__(self, changes):
        self.changes = changes

    def complete(self, system, user):
        return json.dumps(self.changes)


def _fake_llm(monkeypatch, changes=None):
    client = FakeChangeLLM(changes if changes is not None else [])
    monkeypatch.setattr(change_center, "get_llm_client", lambda config: client)
    return client


def _project(admin, name="Demo project"):
    project = Project(user_id=admin.id, name=name)
    db.session.add(project)
    db.session.commit()
    return project


def _meeting(admin, title, transcript, minutes="## Minutes"):
    meeting = Meeting(
        user_id=admin.id, title=title, original_filename="new.txt", stored_filename="",
        status="completed", transcript=transcript, minutes_of_meeting=minutes,
    )
    db.session.add(meeting)
    db.session.commit()
    return meeting


def _task(project, title, owner="", deadline="", evidence="old evidence", status="pending"):
    task = ProjectTask(
        project_id=project.id, title=title, owner=owner or None,
        deadline=deadline or None, evidence=evidence, confirmed=True, status=status,
    )
    db.session.add(task)
    db.session.commit()
    return task


def _candidate(meeting, title, evidence, owner="", deadline="", confidence="high"):
    candidate = ActionCandidate(
        meeting_id=meeting.id, title=title, owner=owner or None,
        deadline=deadline or None, evidence=evidence, confidence=confidence, status="pending",
    )
    db.session.add(candidate)
    db.session.commit()
    return candidate


def test_detection_creates_new_and_duplicate_items_without_touching_tasks(signed_in, admin, monkeypatch):
    project = _project(admin)
    existing = _task(project, "完成接口联调", "张三", "周五")
    meeting = _meeting(
        admin, "Follow-up",
        "张三：接口联调下周完成。\n李四：准备上线材料。",
    )
    duplicate_candidate = _candidate(meeting, "完成接口联调", "接口联调下周完成", "张三")
    new_candidate = _candidate(meeting, "准备上线材料", "准备上线材料", "李四")
    _fake_llm(monkeypatch)

    response = signed_in.post(
        "/changes/detect", data={"project_id": project.id, "meeting_id": meeting.id},
    )

    assert response.status_code == 302
    assert response.headers["Location"].startswith("/changes/")
    change_set = db.session.query(ChangeSet).one()
    changes = db.session.query(TaskChange).order_by(TaskChange.id).all()
    assert len(changes) == 2
    by_type = {change.change_type: change for change in changes}
    assert by_type["new"].candidate_id == new_candidate.id
    assert by_type["duplicate"].candidate_id == duplicate_candidate.id
    assert by_type["duplicate"].task_id == existing.id
    assert by_type["duplicate"].task.title == "完成接口联调"
    assert change_set.status == "pending"
    assert change_set.project_id == project.id
    assert change_set.meeting_id == meeting.id
    assert db.session.get(ProjectTask, existing.id).title == "完成接口联调"
    assert db.session.get(ActionCandidate, duplicate_candidate.id).status == "pending"


def test_llm_updates_are_validated_and_applied_only_after_acceptance(signed_in, admin, monkeypatch):
    project = _project(admin)
    completed_task = _task(project, "完成接口联调", "张三", "周五")
    owner_task = _task(project, "部署上线", "李四", "下周一")
    meeting = _meeting(
        admin, "Weekly",
        "张三：接口联调已经完成了。\n李四：部署上线改由王五负责。\n李四：部署上线延后到下周五。",
    )
    _fake_llm(monkeypatch, [
        {"task_id": completed_task.id, "type": "completed", "new_title": "",
         "new_owner": "", "new_deadline": "", "evidence": "接口联调已经完成了", "confidence": 0.95},
        {"task_id": owner_task.id, "type": "owner_changed", "new_owner": "王五",
         "evidence": "部署上线改由王五负责", "confidence": "high"},
        {"task_id": owner_task.id, "type": "delayed", "new_deadline": "下周五",
         "evidence": "部署上线延后到下周五", "confidence": "medium"},
        {"task_id": completed_task.id, "type": "cancelled",
         "evidence": "这句话不在转写里", "confidence": "high"},
        {"task_id": 99999, "type": "completed",
         "evidence": "接口联调已经完成了", "confidence": "high"},
    ])

    response = signed_in.post(
        "/changes/detect", data={"project_id": project.id, "meeting_id": meeting.id},
    )

    assert response.status_code == 302
    changes = {change.change_type: change for change in db.session.query(TaskChange).all()}
    assert set(changes) == {"completed", "owner_changed", "delayed", "cancelled"}
    assert changes["completed"].confidence == "high"
    assert changes["cancelled"].status == "needs_evidence"
    assert db.session.query(ProjectMeeting).one().project_id == project.id
    assert db.session.get(ProjectTask, completed_task.id).status == "pending"
    assert db.session.get(ProjectTask, owner_task.id).owner == "李四"
    assert db.session.get(ProjectTask, owner_task.id).deadline == "下周一"

    # An unverified change must not be applicable.
    signed_in.post(f"/changes/item/{changes['cancelled'].id}/accept")
    db.session.expire_all()
    assert db.session.get(TaskChange, changes["cancelled"].id).status == "needs_evidence"
    assert db.session.get(ProjectTask, completed_task.id).status == "pending"

    signed_in.post(f"/changes/item/{changes['completed'].id}/accept")
    db.session.expire_all()
    assert db.session.get(ProjectTask, completed_task.id).status == "completed"

    signed_in.post(f"/changes/item/{changes['owner_changed'].id}/accept")
    db.session.expire_all()
    assert db.session.get(ProjectTask, owner_task.id).owner == "王五"

    signed_in.post(f"/changes/item/{changes['delayed'].id}/reject")
    signed_in.post(f"/changes/item/{changes['cancelled'].id}/reject")
    db.session.expire_all()
    assert db.session.get(ProjectTask, owner_task.id).deadline == "下周一"
    assert db.session.get(TaskChange, changes["delayed"].id).status == "rejected"
    assert db.session.get(TaskChange, changes["cancelled"].id).status == "rejected"
    assert db.session.query(ChangeSet).one().status == "resolved"


def test_accepting_new_task_and_merging_duplicate_candidate(signed_in, admin, monkeypatch):
    project = _project(admin)
    _task(project, "完成接口联调", "张三", "周五")
    meeting = _meeting(
        admin, "Follow-up",
        "张三：接口联调下周完成。\n李四：准备上线材料。",
    )
    duplicate_candidate = _candidate(meeting, "完成接口联调", "接口联调下周完成", "张三")
    new_candidate = _candidate(meeting, "准备上线材料", "准备上线材料", "李四", deadline="下周一")
    _fake_llm(monkeypatch)
    signed_in.post("/changes/detect", data={"project_id": project.id, "meeting_id": meeting.id})
    changes = {change.change_type: change for change in db.session.query(TaskChange).all()}

    response = signed_in.post(
        f"/changes/item/{changes['new'].id}/accept", data={"duration_days": "3"},
    )
    assert response.status_code == 302
    db.session.expire_all()
    created = db.session.query(ProjectTask).filter_by(title="准备上线材料").one()
    assert created.project_id == project.id
    assert created.meeting_id == meeting.id
    assert created.owner == "李四"
    assert created.deadline == "下周一"
    assert created.duration_days == 3
    assert created.confirmed is True
    assert db.session.get(ActionCandidate, new_candidate.id).status == "accepted"
    assert db.session.get(TaskChange, changes["new"].id).task_id == created.id

    response = signed_in.post(f"/changes/item/{changes['duplicate'].id}/accept")
    assert response.status_code == 302
    db.session.expire_all()
    assert db.session.get(ActionCandidate, duplicate_candidate.id).status == "merged"
    assert db.session.query(ProjectTask).filter_by(title="完成接口联调").count() == 1
    assert db.session.query(ChangeSet).one().status == "resolved"


def test_detection_is_idempotent_for_same_meeting_and_project(signed_in, admin, monkeypatch):
    project = _project(admin)
    meeting = _meeting(admin, "Follow-up", "李四：准备上线材料。")
    _candidate(meeting, "准备上线材料", "准备上线材料", "李四")
    _fake_llm(monkeypatch)

    signed_in.post("/changes/detect", data={"project_id": project.id, "meeting_id": meeting.id})
    assert db.session.query(ChangeSet).count() == 1
    assert db.session.query(TaskChange).count() == 1

    response = signed_in.post(
        "/changes/detect", data={"project_id": project.id, "meeting_id": meeting.id},
    )

    assert response.status_code == 302
    assert response.headers["Location"].endswith(f"/actions/meeting/{meeting.id}")
    assert db.session.query(ChangeSet).count() == 1
    assert db.session.query(TaskChange).count() == 1


def test_change_review_pages_render(signed_in, admin, monkeypatch):
    project = _project(admin)
    _task(project, "完成接口联调", "张三", "周五")
    meeting = _meeting(
        admin, "Follow-up",
        "张三：接口联调下周完成。\n李四：准备上线材料。",
    )
    _candidate(meeting, "完成接口联调", "接口联调下周完成", "张三")
    _candidate(meeting, "准备上线材料", "准备上线材料", "李四")
    _fake_llm(monkeypatch)
    signed_in.post("/changes/detect", data={"project_id": project.id, "meeting_id": meeting.id})
    change_set = db.session.query(ChangeSet).one()

    detail = signed_in.get(f"/changes/{change_set.id}")
    assert detail.status_code == 200
    assert b"New task" in detail.data
    assert b"Possible duplicate" in detail.data
    assert "准备上线材料".encode() in detail.data

    review = signed_in.get(f"/actions/meeting/{meeting.id}")
    assert review.status_code == 200
    assert b"Check changes against an existing project" in review.data
    assert f'action="/changes/detect"'.encode() in review.data

    project_page = signed_in.get(f"/actions/project/{project.id}")
    assert project_page.status_code == 200
    assert b"Review changes" in project_page.data
    assert "Follow-up".encode() in project_page.data
