from datetime import date

from app.action_center import ActionCandidate, Project, ProjectTask
from app.extensions import db
from app.models import Meeting, User


def _project(user, name="Demo project"):
    project = Project(user_id=user.id, name=name, start_date=date(2026, 1, 2))
    db.session.add(project)
    db.session.commit()
    return project


def _task(project, title, owner=None):
    task = ProjectTask(
        project_id=project.id, title=title, owner=owner,
        confirmed=True, evidence="I will do it.",
    )
    db.session.add(task)
    db.session.commit()
    return task


def _meeting(user, title="Weekly sync"):
    meeting = Meeting(
        user_id=user.id, title=title, original_filename="meeting.txt",
        stored_filename="meeting.txt", status="completed",
    )
    db.session.add(meeting)
    db.session.commit()
    return meeting


def _candidate(meeting, title, owner=None):
    candidate = ActionCandidate(
        meeting_id=meeting.id, title=title, owner=owner, deadline="Friday",
        evidence="I will do it.", confidence="high", status="pending",
    )
    db.session.add(candidate)
    db.session.commit()
    return candidate


def test_owner_aliases_match_login_and_aliases(app, admin):
    admin.set_owner_aliases("xie, 谢\n主办方工作人员, Xie")
    db.session.commit()

    assert admin.owns_task("XIE")
    assert admin.owns_task(" 谢 ")
    assert admin.owns_task("admin")
    assert not admin.owns_task("李四")
    assert admin.owner_aliases == "xie, 谢, 主办方工作人员"


def test_account_aliases_route_saves_and_shows_aliases(signed_in, admin):
    response = signed_in.post(
        "/auth/account/aliases", data={"owner_aliases": "xie, 谢"},
    )

    assert response.status_code == 302
    assert response.headers["Location"].endswith("/auth/account#aliases")
    db.session.expire_all()
    assert db.session.get(User, admin.id).owner_aliases == "xie, 谢"

    page = signed_in.get("/auth/account").get_data(as_text=True)
    assert "Task owner names" in page
    assert "xie, 谢" in page


def test_my_tasks_filters_tasks_and_candidates_by_owner(signed_in, admin):
    admin.set_owner_aliases("xie, 主办方工作人员")
    db.session.commit()
    project = _project(admin)
    _task(project, "Mine by alias", "XIE")
    _task(project, "Mine by login", "admin")
    _task(project, "Not mine", "李四")
    meeting = _meeting(admin)
    _candidate(meeting, "Candidate mine", "主办方工作人员")
    _candidate(meeting, "Candidate other", "Bob")

    body = signed_in.get("/actions/my-tasks").get_data(as_text=True)

    assert "My tasks" in body
    assert "Mine by alias" in body
    assert "Mine by login" in body
    assert "Not mine" not in body
    assert "Candidate mine" in body
    assert "Candidate other" not in body


def test_my_tasks_only_lists_the_users_own_projects(app, client, admin):
    member = User(
        username="member", email="member@example.com", role="user", is_active=True,
    )
    member.set_password("longenough")
    member.set_owner_aliases("xie")
    db.session.add(member)
    db.session.commit()
    member_project = _project(member, "Member project")
    _task(member_project, "Member task", "xie")
    admin_project = _project(admin, "Admin project")
    _task(admin_project, "Admin task", "xie")
    member_meeting = _meeting(member, "Member meeting")
    _candidate(member_meeting, "Member candidate", "Xie")
    admin_meeting = _meeting(admin, "Admin meeting")
    _candidate(admin_meeting, "Admin candidate", "xie")

    client.post(
        "/auth/login", data={"username": "member", "password": "longenough"},
    )
    body = client.get("/actions/my-tasks").get_data(as_text=True)

    assert "Member task" in body
    assert "Member candidate" in body
    assert "Admin task" not in body
    assert "Admin candidate" not in body


def test_my_tasks_shows_the_source_meeting(signed_in, admin):
    admin.set_owner_aliases("主办方工作人员")
    db.session.commit()
    project = _project(admin)
    meeting = _meeting(admin, "Weekly sync")
    task = ProjectTask(
        project_id=project.id, meeting_id=meeting.id, title="Source task",
        owner="主办方工作人员", confirmed=True, evidence="I will do it.",
    )
    db.session.add(task)
    db.session.commit()

    body = signed_in.get("/actions/my-tasks").get_data(as_text=True)

    assert "Source meeting" in body
    assert "Weekly sync" in body
    assert f"/meetings/{meeting.id}" in body
