"""Celery task for optional background project-file indexing."""
import logging

from app.extensions import celery, db
from app.assistant.indexing import index_project_file
from app.assistant.models import ProjectFile

log = logging.getLogger("mom.task")


@celery.task(bind=True, name="app.tasks.assistant.index_project_file")
def index_project_file_task(self, file_id: int) -> dict:
    project_file = db.session.get(ProjectFile, file_id)
    if project_file is None:
        log.warning("Project file %s no longer exists", file_id)
        return {"file_id": file_id, "status": "missing"}
    project_file = index_project_file(project_file)
    return {"file_id": file_id, "status": project_file.status}
