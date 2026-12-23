from datetime import date

from app.action_center import Project, ProjectMeeting, ProjectTask
from app.extensions import db
from app.models import Meeting, User


def _project(user, name="Meeting project"):
    project = Project(
        user_id=user.id, name=name, start_date=date(2026, 1, 2),
    )
    db.session.add(project)
    db.session.commit()
    return project


def _meeting(user, title):
    meeting = Meeting(
        user_id=user.id, title=title, original_filename="meeting.txt",
        stored_filename="meeting.txt", status="completed",
    )
    db.session.add(meeting)
    db.session.commit()
    return meeting


def _link(signed_in, project, meeting, confirm=True):
    data = {"meeting_id": str(meeting.id)}
    if confirm:
        data["confirm"] = "1"
    return signed_in.post(
        f"/actions/project/{project.id}/meetings", data=data,
    )


def test_linking_a_meeting_requires_manual_confirmation(signed_in, admin):
    project = _project(admin)
    meeting = _meeting(admin, "Kickoff")

    response = _link(signed_in, project, meeting, confirm=False)

    assert response.status_code == 302
    assert db.session.query(ProjectMeeting).count() == 0
    page = signed_in.get(f"/actions/project/{project.id}").get_data(as_text=True)
    assert "Confirm that this meeting belongs to the project." in page

    response = _link(signed_in, project, meeting)

    assert response.status_code == 302
    link = db.session.query(ProjectMeeting).one()
    assert link.project_id == project.id
    assert link.meeting_id == meeting.id
    assert link.confirmed_by_id == admin.id
    assert link.confirmed_at is not None


def test_project_can_contain_multiple_confirmed_meetings(signed_in, admin):
    project = _project(admin)
    first = _meeting(admin, "Kickoff")
    second = _meeting(admin, "Follow-up")
    _meeting(admin, "Still available")

    _link(signed_in, project, first)
    _link(signed_in, project, second)
    _link(signed_in, project, first)  # duplicate is ignored

    assert db.session.query(ProjectMeeting).count() == 2
    page = signed_in.get(f"/actions/project/{project.id}").get_data(as_text=True)
    assert "Kickoff" in page
    assert "Follow-up" in page
    assert "2 linked" in page
    assert 'name="confirm"' in page
    assert "I confirm this meeting belongs to" in page


def test_linked_meetings_are_removed_from_the_available_select(signed_in, admin):
    project = _project(admin)
    linked = _meeting(admin, "Linked meeting")
    available = _meeting(admin, "Available meeting")
    _link(signed_in, project, linked)

    page = signed_in.get(f"/actions/project/{project.id}").get_data(as_text=True)

    assert f'<option value="{linked.id}"' not in page
    assert f'<option value="{available.id}"' in page


def test_unlinking_a_meeting_keeps_the_other_links(signed_in, admin):
    project = _project(admin)
    first = _meeting(admin, "First meeting")
    second = _meeting(admin, "Second meeting")
    _link(signed_in, project, first)
    _link(signed_in, project, second)

    response = signed_in.post(
        f"/actions/project/{project.id}/meetings/{first.id}/unlink",
    )

    assert response.status_code == 302
    links = db.session.query(ProjectMeeting).all()
    assert len(links) == 1
    assert links[0].meeting_id == second.id


def test_member_can_only_link_their_own_meetings(app, client, admin):
    member = User(
        username="member", email="member@example.com", role="user", is_active=True,
    )
    member.set_password("longenough")
    db.session.add(member)
    db.session.commit()
    project = _project(member)
    member_meeting = _meeting(member, "Member meeting")
    admin_meeting = _meeting(admin, "Admin meeting")
    client.post(
        "/auth/login", data={"username": "member", "password": "longenough"},
    )

    page = client.get(f"/actions/project/{project.id}").get_data(as_text=True)
    assert "Member meeting" in page
    assert "Admin meeting" not in page

    response = _link(client, project, admin_meeting)
    assert response.status_code == 404
    assert db.session.query(ProjectMeeting).count() == 0

    response = _link(client, project, member_meeting)
    assert response.status_code == 302
    assert db.session.query(ProjectMeeting).count() == 1


def test_a_meeting_can_only_belong_to_one_project(signed_in, admin):
    first = _project(admin, "First")
    second = _project(admin, "Second")
    meeting = _meeting(admin, "Shared meeting")
    _link(signed_in, first, meeting)

    response = _link(signed_in, second, meeting)

    assert response.status_code == 302
    assert db.session.query(ProjectMeeting).one().project_id == first.id
    with signed_in.session_transaction() as session:
        flashes = session.get("_flashes", [])
    assert any("another project" in message for _, message in flashes)


def test_unlinking_is_blocked_while_the_meeting_has_tasks(signed_in, admin):
    project = _project(admin, "With tasks")
    meeting = _meeting(admin, "Has tasks")
    _link(signed_in, project, meeting)
    task = ProjectTask(
        project_id=project.id, meeting_id=meeting.id, title="Task",
        evidence="quote", confirmed=True,
    )
    db.session.add(task)
    db.session.commit()

    response = signed_in.post(
        f"/actions/project/{project.id}/meetings/{meeting.id}/unlink",
    )

    assert response.status_code == 302
    assert db.session.query(ProjectMeeting).count() == 1
    assert db.session.get(ProjectTask, task.id) is not None


def test_link_meeting_is_presented_in_a_modal(signed_in, admin):
    project = _project(admin)
    _meeting(admin, "Modal meeting")

    page = signed_in.get(f"/actions/project/{project.id}").get_data(as_text=True)

    assert 'data-modal-open="link-meeting-modal"' in page
    assert 'id="link-meeting-modal"' in page
    assert "I confirm this meeting belongs to" in page
