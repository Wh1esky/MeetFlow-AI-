import re
from datetime import date

from app.action_center import Project, ProjectTask
from app.change_center import ChangeSet, TaskChange
from app.extensions import db
from app.scheduling import ScheduleVersion, has_deadline_risk, schedule_project


def _project(admin, *, start=date(2026, 1, 2), workdays="1,2,3,4,5", holidays=""):
    project = Project(
        user_id=admin.id, name="Schedule project", start_date=start,
        working_days=workdays, non_working_dates=holidays,
    )
    db.session.add(project)
    db.session.commit()
    return project


def _task(project, title, *, duration=None, deadline=None, locked=False, start=None, due=None):
    task = ProjectTask(
        project_id=project.id, title=title, duration_days=duration, deadline_date=deadline,
        date_locked=locked, start_date=start, due_date=due, confirmed=True, evidence="quote",
    )
    db.session.add(task)
    db.session.commit()
    return task


def test_schedule_skips_weekends_and_honours_dependencies(app, admin):
    project = _project(admin)
    first = _task(project, "First", duration=2)
    second = _task(project, "Second", duration=2)
    second.depends_on_id = first.id
    db.session.commit()

    warnings = schedule_project(project)

    assert warnings == []
    assert first.start_date == date(2026, 1, 2)
    assert first.due_date == date(2026, 1, 5)
    assert second.start_date == date(2026, 1, 6)
    assert second.due_date == date(2026, 1, 7)


def test_schedule_moves_weekend_start_and_skips_holidays(app, admin):
    project = _project(admin, start=date(2026, 1, 3), holidays="2026-01-05")
    task = _task(project, "Task", duration=2)

    schedule_project(project)

    assert task.start_date == date(2026, 1, 6)
    assert task.due_date == date(2026, 1, 7)


def test_schedule_reports_deadline_conflicts_and_missing_duration(app, admin):
    project = _project(admin)
    conflict = _task(project, "Conflict", duration=2, deadline=date(2026, 1, 2))
    no_duration = _task(project, "No duration", deadline=date(2026, 1, 10))

    warnings = schedule_project(project)

    assert conflict.start_date == date(2026, 1, 2)
    assert no_duration.start_date is None
    assert no_duration.due_date is None
    assert any("Conflict" in warning and "deadline" in warning for warning in warnings)
    assert any("No duration" in warning and "no duration" in warning for warning in warnings)


def test_schedule_keeps_locked_dates_and_warns_about_conflicts(app, admin):
    project = _project(admin)
    first = _task(project, "First", duration=2)
    locked = _task(
        project, "Locked", duration=1, locked=True,
        start=date(2026, 1, 2), due=date(2026, 1, 2),
    )
    locked.depends_on_id = first.id
    db.session.commit()

    warnings = schedule_project(project)

    assert locked.start_date == date(2026, 1, 2)
    assert locked.due_date == date(2026, 1, 2)
    assert any("Locked" in warning and "locked start" in warning for warning in warnings)


def test_schedule_reports_cycles_without_raising(app, admin):
    project = _project(admin)
    first = _task(project, "A", duration=1)
    second = _task(project, "B", duration=1)
    first.depends_on_id = second.id
    second.depends_on_id = first.id
    first.start_date = date(2026, 1, 2)
    first.due_date = date(2026, 1, 2)
    db.session.commit()

    warnings = schedule_project(project)

    assert any("Circular dependency" in warning for warning in warnings)
    assert first.start_date is None
    assert second.start_date is None


def test_schedule_preserves_completed_dates_and_constrains_successor(app, admin):
    project = _project(admin, start=date(2026, 1, 2))
    done = _task(project, "Done", duration=1)
    done.status = "completed"
    done.start_date = date(2026, 1, 1)
    done.due_date = date(2026, 1, 2)
    successor = _task(project, "Successor", duration=2)
    successor.depends_on_id = done.id
    db.session.commit()

    warnings = schedule_project(project)

    assert done.start_date == date(2026, 1, 1)
    assert done.due_date == date(2026, 1, 2)
    assert successor.start_date == date(2026, 1, 5)
    assert successor.due_date == date(2026, 1, 6)
    assert warnings == []


def test_schedule_ignores_dependencies_on_cancelled_tasks(app, admin):
    project = _project(admin, start=date(2026, 1, 2))
    cancelled = _task(project, "Cancelled", duration=2)
    cancelled.status = "cancelled"
    cancelled.start_date = date(2026, 1, 2)
    cancelled.due_date = date(2026, 1, 5)
    successor = _task(project, "Successor", duration=2)
    successor.depends_on_id = cancelled.id
    db.session.commit()

    warnings = schedule_project(project)

    assert cancelled.start_date == date(2026, 1, 2)
    assert cancelled.due_date == date(2026, 1, 5)
    assert successor.start_date == date(2026, 1, 2)
    assert successor.due_date == date(2026, 1, 5)
    assert any("Successor" in warning and "cancelled" in warning for warning in warnings)


def test_completed_task_without_dates_blocks_successor(app, admin):
    project = _project(admin, start=date(2026, 1, 2))
    done = _task(project, "Done", duration=1)
    done.status = "completed"
    done.start_date = None
    done.due_date = None
    successor = _task(project, "Successor", duration=1)
    successor.depends_on_id = done.id
    db.session.commit()

    warnings = schedule_project(project)

    assert successor.start_date is None
    assert any("Done" in warning and "not scheduled" in warning for warning in warnings)


def test_gantt_hides_cancelled_tasks_and_marks_completed(signed_in, admin):
    project = _project(admin)
    done = _task(project, "Done", duration=1)
    done.status = "completed"
    done.start_date = date(2026, 1, 2)
    done.due_date = date(2026, 1, 2)
    cancelled = _task(project, "Cancelled", duration=1)
    cancelled.status = "cancelled"
    cancelled.start_date = date(2026, 1, 5)
    cancelled.due_date = date(2026, 1, 5)
    _task(project, "Active", duration=1)
    db.session.commit()

    body = signed_in.get(f"/actions/project/{project.id}").get_data(as_text=True)

    assert f'data-task-id="{done.id}"' in body
    assert f'data-task-id="{cancelled.id}"' not in body
    assert "gantt-bar-completed" in body
    assert "Cancelled tasks are hidden from this chart." in body


def test_reschedule_route_saves_settings_version_and_warnings(signed_in, admin):
    project = _project(admin)
    task = _task(project, "Conflict", duration=2, deadline=date(2026, 1, 2))

    response = signed_in.post(
        f"/actions/project/{project.id}/schedule",
        data={
            "schedule_form": "1",
            "project_start": "2026-01-02",
            "working_day": ["1", "2", "3", "4", "5"],
            "non_working_dates": "",
        },
    )

    assert response.status_code == 302
    db.session.expire_all()
    assert db.session.get(ProjectTask, task.id).start_date == date(2026, 1, 2)
    version = db.session.query(ScheduleVersion).one()
    assert version.project_id == project.id
    assert version.warning_list
    assert db.session.get(Project, project.id).working_days == "1,2,3,4,5"

    page = signed_in.get(f"/actions/project/{project.id}")
    assert page.status_code == 200
    assert b"Schedule warnings" in page.data
    assert b"Export CSV" in page.data


def test_task_edit_updates_schedule_fields(signed_in, admin):
    project = _project(admin)
    task = _task(project, "Original", duration=1)
    dependency = _task(project, "Dependency", duration=1)

    response = signed_in.post(
        f"/actions/task/{task.id}/edit",
        data={
            "title": "Updated",
            "owner": "Alice",
            "status": "in_progress",
            "deadline": "next Friday",
            "deadline_date": "2026-01-09",
            "duration_days": "3",
            "depends_on_id": str(dependency.id),
            "start_date": "2026-01-05",
            "due_date": "2026-01-07",
            "date_locked": "1",
        },
    )

    assert response.status_code == 302
    db.session.expire_all()
    updated = db.session.get(ProjectTask, task.id)
    assert updated.title == "Updated"
    assert updated.owner == "Alice"
    assert updated.status == "in_progress"
    assert updated.deadline == "next Friday"
    assert updated.deadline_date == date(2026, 1, 9)
    assert updated.duration_days == 3
    assert updated.depends_on_id == dependency.id
    assert updated.start_date == date(2026, 1, 5)
    assert updated.due_date == date(2026, 1, 7)
    assert updated.date_locked is True
    assert signed_in.get(f"/actions/task/{task.id}").status_code == 200


def test_editing_task_dates_locks_the_task_automatically(signed_in, admin):
    project = _project(admin)
    task = _task(project, "Manual dates", duration=2)

    response = signed_in.post(
        f"/actions/task/{task.id}/edit",
        data={
            "title": "Manual dates",
            "status": "pending",
            "start_date": "2026-01-05",
            "due_date": "2026-01-06",
        },
    )

    assert response.status_code == 302
    db.session.expire_all()
    updated = db.session.get(ProjectTask, task.id)
    assert updated.start_date == date(2026, 1, 5)
    assert updated.due_date == date(2026, 1, 6)
    assert updated.date_locked is True


def test_status_update_does_not_clear_dependency(signed_in, admin):
    project = _project(admin)
    task = _task(project, "Task", duration=1)
    dependency = _task(project, "Dependency", duration=1)
    task.depends_on_id = dependency.id
    db.session.commit()

    signed_in.post(
        f"/actions/task/{task.id}/update",
        data={"status": "in_progress"},
    )

    db.session.expire_all()
    updated = db.session.get(ProjectTask, task.id)
    assert updated.status == "in_progress"
    assert updated.depends_on_id == dependency.id


def test_csv_export_lists_tasks(signed_in, admin):
    project = _project(admin)
    task = _task(project, "导出任务", duration=2)

    response = signed_in.get(f"/actions/project/{project.id}/export.csv")

    assert response.status_code == 200
    assert "text/csv" in response.headers["Content-Type"]
    assert "attachment" in response.headers["Content-Disposition"]
    body = response.get_data(as_text=True)
    assert "导出任务" in body
    assert "Task" in body


def test_project_page_renders_gantt_dependency_lines_and_zoom(signed_in, admin):
    project = _project(admin)
    first = _task(project, "First", duration=2)
    second = _task(project, "Second", duration=2)
    second.depends_on_id = first.id
    db.session.commit()

    signed_in.post(
        f"/actions/project/{project.id}/schedule",
        data={
            "schedule_form": "1",
            "project_start": "2026-01-02",
            "working_day": ["1", "2", "3", "4", "5"],
            "non_working_dates": "",
        },
    )

    body = signed_in.get(f"/actions/project/{project.id}").get_data(as_text=True)
    assert 'class="gantt-deps"' in body
    assert "gantt-dep-line" in body
    assert "marker-end" in body
    assert "zoom=week" in body
    assert "zoom=month" in body
    assert "data-px-per-day" in body
    assert "data-shift-url" in body
    assert signed_in.get(f"/actions/project/{project.id}?zoom=month").status_code == 200


def test_gantt_drag_shift_moves_and_locks_task(signed_in, admin):
    project = _project(admin, start=date(2026, 1, 5))
    task = _task(project, "Move me", duration=2)
    signed_in.post(
        f"/actions/project/{project.id}/schedule",
        data={
            "schedule_form": "1",
            "project_start": "2026-01-05",
            "working_day": ["1", "2", "3", "4", "5"],
            "non_working_dates": "",
        },
    )
    db.session.expire_all()
    task = db.session.get(ProjectTask, task.id)

    response = signed_in.post(f"/actions/task/{task.id}/shift", json={"days": 2})

    assert response.status_code == 200
    assert response.get_json()["ok"] is True
    db.session.expire_all()
    moved = db.session.get(ProjectTask, task.id)
    assert moved.start_date == date(2026, 1, 7)
    assert moved.due_date == date(2026, 1, 8)
    assert moved.date_locked is True

    response = signed_in.post(f"/actions/task/{task.id}/shift", json={"days": -10})
    assert response.status_code == 400

    moved.status = "completed"
    db.session.commit()
    response = signed_in.post(f"/actions/task/{task.id}/shift", json={"days": 1})
    assert response.status_code == 400


def test_manual_task_can_be_added_and_placed_on_the_gantt(signed_in, admin):
    project = _project(admin)

    response = signed_in.post(
        f"/actions/project/{project.id}/tasks",
        data={
            "title": "手动任务",
            "owner": "Alice",
            "duration_days": "2",
            "deadline_date": "2026-01-09",
            "depends_on_id": "",
            "recalculate": "1",
        },
    )

    assert response.status_code == 302
    task = db.session.query(ProjectTask).filter_by(title="手动任务").one()
    assert task.meeting_id is None
    assert task.confirmed is True
    assert task.evidence == ""
    assert task.start_date == date(2026, 1, 2)
    assert task.due_date == date(2026, 1, 5)
    assert db.session.query(ScheduleVersion).count() == 1
    page = signed_in.get(f"/actions/project/{project.id}").get_data(as_text=True)
    assert "Add task manually" in page
    assert "手动任务" in page
    assert f'data-task-id="{task.id}"' in page


def test_manual_task_without_recalculate_stays_unscheduled(signed_in, admin):
    project = _project(admin)

    signed_in.post(
        f"/actions/project/{project.id}/tasks",
        data={"title": "Unscheduled manual", "duration_days": "2"},
    )

    task = db.session.query(ProjectTask).filter_by(title="Unscheduled manual").one()
    assert task.start_date is None
    assert task.due_date is None
    assert db.session.query(ScheduleVersion).count() == 0


def test_deadline_risk_flag_matches_schedule_warnings(app, admin):
    project = _project(admin)
    risky = _task(project, "Risky", duration=2, deadline=date(2026, 1, 2))
    done = _task(project, "Done", duration=2, deadline=date(2026, 1, 2))
    done.status = "completed"
    done.start_date = date(2026, 1, 2)
    done.due_date = date(2026, 1, 5)
    db.session.commit()

    warnings = schedule_project(project)

    assert has_deadline_risk(risky)
    assert not has_deadline_risk(done)
    assert any("Risky" in warning and "after the deadline" in warning for warning in warnings)


def test_gantt_highlights_my_tasks_and_deadline_risk_and_exports_svg(signed_in, admin):
    import xml.etree.ElementTree as ET

    admin.set_owner_aliases("Alice")
    db.session.commit()
    project = _project(admin)
    task = _task(
        project, "Risky task", duration=2, deadline=date(2026, 1, 2),
        start=date(2026, 1, 2), due=date(2026, 1, 5),
    )
    task.owner = "Alice"
    db.session.commit()

    page = signed_in.get(f"/actions/project/{project.id}").get_data(as_text=True)
    assert "flag-mine" in page
    assert "flag-risk" in page
    assert "gantt-bar-risk" in page
    assert "Export PNG" in page
    assert f"/actions/project/{project.id}/gantt.svg" in page

    response = signed_in.get(f"/actions/project/{project.id}/gantt.svg")
    assert response.status_code == 200
    assert "image/svg+xml" in response.headers["Content-Type"]
    body = response.get_data(as_text=True)
    assert "Risky task" in body
    assert "Alice" in body
    ET.fromstring(body)


def test_gantt_shows_two_calendar_months_with_weekdays(signed_in, admin):
    project = _project(admin)
    _task(
        project, "January task", duration=2,
        start=date(2026, 1, 2), due=date(2026, 1, 5),
    )
    db.session.commit()

    body = signed_in.get(f"/actions/project/{project.id}").get_data(as_text=True)

    assert "2026-01-01" in body
    assert "2026-02-28" in body
    assert "gantt-month-tick" in body
    assert "gantt-day-tick" in body
    assert "gantt-day-weekday" in body
    assert "gantt-day-weekday\">四<" in body
    assert "gantt-day-weekend" in body
    assert "2026-01" in body
    assert "2026-02" in body
    assert "gantt-scroll" in body
    width = int(re.search(r'class="gantt-timeline" style="width: (\d+)px"', body).group(1))
    assert width >= 1200

    svg = signed_in.get(f"/actions/project/{project.id}/gantt.svg").get_data(as_text=True)
    assert "2026-01" in svg
    assert "2026-02" in svg
    assert "四" in svg


def test_task_can_be_deleted_from_the_project(signed_in, admin):
    project = _project(admin)
    task = _task(project, "Remove me", duration=1)

    response = signed_in.post(f"/actions/task/{task.id}/delete")

    assert response.status_code == 302
    assert db.session.get(ProjectTask, task.id) is None


def test_task_delete_is_blocked_by_dependents(signed_in, admin):
    project = _project(admin)
    parent = _task(project, "Parent", duration=1)
    child = _task(project, "Child", duration=1)
    child.depends_on_id = parent.id
    db.session.commit()

    response = signed_in.post(f"/actions/task/{parent.id}/delete")

    assert response.status_code == 302
    assert db.session.get(ProjectTask, parent.id) is not None
    assert db.session.get(ProjectTask, child.id) is not None
    with signed_in.session_transaction() as session:
        flashes = session.get("_flashes", [])
    assert any("depend on it" in message for _, message in flashes)


def test_task_delete_is_blocked_by_pending_changes(signed_in, admin):
    project = _project(admin)
    task = _task(project, "Has pending change", duration=1)
    change_set = ChangeSet(user_id=admin.id, project_id=project.id, status="pending")
    db.session.add(change_set)
    db.session.flush()
    db.session.add(TaskChange(
        change_set_id=change_set.id, change_type="completed", task_id=task.id,
        title=task.title, payload="{}", evidence="", confidence="high",
        status="pending", dedupe_key="completed:test",
    ))
    db.session.commit()

    response = signed_in.post(f"/actions/task/{task.id}/delete")

    assert response.status_code == 302
    assert db.session.get(ProjectTask, task.id) is not None
    with signed_in.session_transaction() as session:
        flashes = session.get("_flashes", [])
    assert any("unresolved change proposals" in message for _, message in flashes)


def test_project_task_table_has_crud_controls(signed_in, admin):
    project = _project(admin)
    task = _task(project, "Editable task", duration=1)

    body = signed_in.get(f"/actions/project/{project.id}").get_data(as_text=True)

    assert "task-filter" in body
    assert "Add task" in body
    assert f"/actions/task/{task.id}/delete" in body
    assert ">Edit<" in body
    assert ">Delete<" in body
    assert "Delete task" in signed_in.get(f"/actions/task/{task.id}").get_data(as_text=True)


def test_project_page_uses_modals_for_task_and_schedule_actions(signed_in, admin):
    project = _project(admin)

    body = signed_in.get(f"/actions/project/{project.id}").get_data(as_text=True)

    assert 'id="add-task-modal"' in body
    assert 'id="schedule-modal"' in body
    assert 'data-modal-open="add-task-modal"' in body
    assert 'data-modal-open="schedule-modal"' in body
    assert f'action="/actions/project/{project.id}/tasks"' in body
    assert f'action="/actions/project/{project.id}/schedule"' in body
