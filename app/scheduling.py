"""Deterministic working-day scheduling and schedule version history."""
import json
import re
from collections import deque
from datetime import date, timedelta

from app.action_center import ProjectTask
from app.extensions import db
from app.models import utcnow

DEFAULT_WORKDAYS = {1, 2, 3, 4, 5}
ACTIVE_TASK_STATUSES = {"pending", "in_progress"}


def has_deadline_risk(task):
    """An active scheduled task that is planned to finish after its deadline."""
    return bool(
        task.status in ACTIVE_TASK_STATUSES
        and task.due_date is not None
        and task.deadline_date is not None
        and task.due_date > task.deadline_date
    )


class ScheduleVersion(db.Model):
    __tablename__ = "schedule_version"

    id = db.Column(db.Integer, primary_key=True)
    project_id = db.Column(
        db.Integer, db.ForeignKey("project.id", ondelete="CASCADE"), nullable=False, index=True
    )
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True)
    created_at = db.Column(db.DateTime, default=utcnow, index=True)
    project_start = db.Column(db.Date)
    working_days = db.Column(db.String(32))
    non_working_dates = db.Column(db.Text)
    snapshot = db.Column(db.Text, nullable=False, default="[]")
    warnings = db.Column(db.Text, nullable=False, default="[]")

    project = db.relationship("Project", lazy="joined")

    @property
    def warning_list(self):
        try:
            value = json.loads(self.warnings or "[]")
        except (TypeError, ValueError):
            return []
        return value if isinstance(value, list) else []

    @property
    def task_count(self):
        try:
            value = json.loads(self.snapshot or "[]")
        except (TypeError, ValueError):
            return 0
        return len(value) if isinstance(value, list) else 0


def parse_working_days(value):
    if value is None:
        return set(DEFAULT_WORKDAYS)
    if isinstance(value, (set, frozenset, list, tuple)):
        text = ",".join(str(item) for item in value)
    else:
        text = str(value)
    days = set()
    for part in re.split(r"[,\s]+", text.strip()):
        try:
            day = int(part)
        except ValueError:
            continue
        if 1 <= day <= 7:
            days.add(day)
    return days or set(DEFAULT_WORKDAYS)


def parse_holidays(value):
    """Return (set of dates, invalid tokens) from a comma/space separated string."""
    if value is None:
        return set(), []
    if isinstance(value, (set, frozenset, list, tuple)):
        text = ",".join(str(item) for item in value)
    else:
        text = str(value)
    dates, invalid = set(), []
    for part in re.split(r"[,;\s]+", text.strip()):
        if not part:
            continue
        try:
            dates.add(date.fromisoformat(part))
        except ValueError:
            invalid.append(part)
    return dates, invalid


def format_working_days(days):
    return ",".join(str(day) for day in sorted(set(days)))


def format_holidays(days):
    return ", ".join(sorted(day.isoformat() for day in days))


def is_working_day(day, workdays, holidays):
    return day.weekday() + 1 in workdays and day not in holidays


def next_working_day(day, workdays, holidays):
    workdays = set(workdays) if workdays else set(DEFAULT_WORKDAYS)
    current = day
    while not is_working_day(current, workdays, holidays):
        current += timedelta(days=1)
    return current


def add_working_days(start, duration, workdays, holidays):
    """Inclusive finish date after counting `duration` working days."""
    workdays = set(workdays) if workdays else set(DEFAULT_WORKDAYS)
    current = next_working_day(start, workdays, holidays)
    remaining = max(1, int(duration))
    while remaining > 1:
        current += timedelta(days=1)
        if is_working_day(current, workdays, holidays):
            remaining -= 1
    return current


def schedule_project(project, project_start=None, workdays=None, holidays=None):
    """Schedule confirmed tasks and return human-readable warnings.

    Only pending and in-progress tasks are recalculated. Completed tasks keep
    their dates and can still constrain successors; cancelled tasks are excluded
    and their dependency links are ignored. Empty durations leave a task
    unscheduled. Locked tasks keep their dates and only produce conflict
    warnings. Circular dependency chains are not raised; they are returned as
    warnings and the affected unlocked tasks are left unscheduled.
    """
    workdays = set(workdays) if workdays else parse_working_days(project.working_days)
    if holidays is None:
        holidays, _ = parse_holidays(project.non_working_dates)
    start = project_start or project.start_date or date.today()
    all_tasks = {task.id: task for task in project.tasks}
    cancelled_ids = {
        task.id for task in project.tasks if task.status == "cancelled"
    }
    completed = {
        task.id: task for task in project.tasks
        if task.confirmed and task.status == "completed"
    }
    active = {
        task.id: task for task in project.tasks
        if task.confirmed and task.status in ACTIVE_TASK_STATUSES
    }
    tasks = {**active, **completed}
    warnings = []

    children = {task_id: [] for task_id in tasks}
    indegree = {task_id: 0 for task_id in tasks}
    for task in active.values():
        dependency_id = task.depends_on_id
        if dependency_id is None:
            continue
        if dependency_id in cancelled_ids:
            predecessor = all_tasks.get(dependency_id)
            warnings.append(
                f"{task.title}: predecessor "
                f"{predecessor.title if predecessor else '(deleted)'} was cancelled; "
                "the dependency was ignored."
            )
        elif dependency_id in tasks:
            indegree[task.id] += 1
            children[dependency_id].append(task.id)
        else:
            warnings.append(
                f"{task.title}: dependency is missing or not confirmed and was ignored."
            )

    queue = deque(task_id for task_id, degree in indegree.items() if degree == 0)
    order = []
    while queue:
        task_id = queue.popleft()
        order.append(task_id)
        for child_id in children[task_id]:
            indegree[child_id] -= 1
            if indegree[child_id] == 0:
                queue.append(child_id)
    remaining = [task_id for task_id in tasks if task_id not in set(order)]
    if remaining:
        titles = ", ".join(tasks[task_id].title for task_id in remaining)
        warnings.append(
            "Circular dependency detected or blocked by one; these tasks were not scheduled: "
            + titles
        )

    scheduled = set()
    for task_id in order:
        task = tasks[task_id]
        if task_id in completed:
            if task.due_date:
                scheduled.add(task_id)
            continue
        predecessor = tasks.get(task.depends_on_id)

        if task.date_locked:
            if not task.start_date or not task.due_date:
                warnings.append(
                    f"{task.title}: dates are locked but start or due date is missing; not scheduled."
                )
                continue
            if task.start_date > task.due_date:
                warnings.append(
                    f"{task.title}: locked start date is after its due date."
                )
            if predecessor is not None:
                if predecessor.id in scheduled and predecessor.due_date:
                    required = next_working_day(
                        predecessor.due_date + timedelta(days=1), workdays, holidays,
                    )
                    if task.start_date < required:
                        warnings.append(
                            f"{task.title}: locked start {task.start_date.isoformat()} is before "
                            f"predecessor {predecessor.title} finishes "
                            f"({predecessor.due_date.isoformat()}); dates were kept."
                        )
                else:
                    warnings.append(
                        f"{task.title}: predecessor {predecessor.title} is not scheduled; "
                        "locked dates were kept."
                    )
            if has_deadline_risk(task):
                warnings.append(
                    f"{task.title}: locked due date {task.due_date.isoformat()} is after the "
                    f"deadline {task.deadline_date.isoformat()}."
                )
            scheduled.add(task.id)
            continue

        if not task.duration_days or task.duration_days <= 0:
            task.start_date = None
            task.due_date = None
            if task.deadline_date:
                warnings.append(
                    f"{task.title}: a deadline is set but there is no duration; "
                    "add a duration to schedule it."
                )
            continue

        if predecessor is not None:
            if predecessor.id not in scheduled or not predecessor.due_date:
                task.start_date = None
                task.due_date = None
                warnings.append(
                    f"{task.title}: predecessor {predecessor.title} is not scheduled; "
                    "this task cannot be scheduled."
                )
                continue
            earliest = next_working_day(
                predecessor.due_date + timedelta(days=1), workdays, holidays,
            )
        else:
            earliest = next_working_day(start, workdays, holidays)

        task.start_date = earliest
        task.due_date = add_working_days(earliest, task.duration_days, workdays, holidays)
        scheduled.add(task.id)
        if has_deadline_risk(task):
            warnings.append(
                f"{task.title}: scheduled due date {task.due_date.isoformat()} is after the "
                f"deadline {task.deadline_date.isoformat()}."
            )

    for task_id in remaining:
        task = tasks[task_id]
        if not task.date_locked:
            task.start_date = None
            task.due_date = None

    return warnings


def save_schedule_version(project, user_id, warnings, workdays, holidays):
    project_start = project.start_date
    snapshot = []
    for task in project.tasks:
        if not task.confirmed:
            continue
        snapshot.append({
            "id": task.id,
            "title": task.title,
            "start_date": task.start_date.isoformat() if task.start_date else None,
            "due_date": task.due_date.isoformat() if task.due_date else None,
            "duration_days": task.duration_days,
            "status": task.status,
            "locked": bool(task.date_locked),
            "depends_on_id": task.depends_on_id,
        })
    version = ScheduleVersion(
        project_id=project.id,
        user_id=user_id,
        project_start=project_start,
        working_days=format_working_days(workdays),
        non_working_dates=format_holidays(holidays),
        snapshot=json.dumps(snapshot, ensure_ascii=False),
        warnings=json.dumps(warnings, ensure_ascii=False),
    )
    db.session.add(version)
    return version
