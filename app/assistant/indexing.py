"""Project-file storage and knowledge indexing."""
import json
import mimetypes
import uuid
from pathlib import Path

from flask import current_app
from sqlalchemy import or_

from app.extensions import db
from app.models import utcnow
from app.assistant.models import KnowledgeChunk, ProjectFile
from app.assistant.embeddings import embed_chunks
from app.assistant.sparse import sparse_chunks
from app.assistant.retrieval import (
    delete_chunks_fts, ensure_fts_schema, index_chunk_fts,
)
from app.assistant.text_extract import (
    MAX_PROJECT_FILE_BYTES, PROJECT_FILE_EXTENSIONS, bytes_digest, chunk_source, extract_text,
    extension_of, source_digest,
)


def project_files_root(project_id: int) -> Path:
    path = Path(current_app.config["DATA_DIR"]) / "project_files" / str(project_id)
    path.mkdir(parents=True, exist_ok=True)
    return path


def stored_file_path(project_file: ProjectFile) -> Path:
    return project_files_root(project_file.project_id) / project_file.stored_filename


def new_stored_filename(filename: str) -> str:
    extension = extension_of(filename)
    if extension not in PROJECT_FILE_EXTENSIONS:
        raise ValueError(f"Unsupported project file type: {extension or 'unknown'}.")
    return f"{uuid.uuid4().hex}{extension}"


def create_project_file(project, filename: str, data: bytes, uploaded_by_id: int) -> ProjectFile:
    extension = extension_of(filename)
    if extension not in PROJECT_FILE_EXTENSIONS:
        raise ValueError(f"Unsupported project file type: {extension or 'unknown'}.")
    if not data:
        raise ValueError("The uploaded file is empty.")
    if len(data) > MAX_PROJECT_FILE_BYTES:
        raise ValueError("File is larger than the 10 MB project-file limit.")
    stored_filename = new_stored_filename(filename)
    target = project_files_root(project.id) / stored_filename
    target.write_bytes(data)
    project_file = ProjectFile(
        project_id=project.id,
        uploaded_by_id=uploaded_by_id,
        filename=filename[:255],
        stored_filename=stored_filename,
        mime_type=mimetypes.guess_type(filename)[0] or "application/octet-stream",
        file_size=len(data),
        sha256=bytes_digest(data),
        status="pending",
    )
    db.session.add(project_file)
    db.session.commit()
    return project_file


def delete_chunks(chunks: list[KnowledgeChunk]) -> None:
    if not chunks:
        return
    delete_chunks_fts([chunk.id for chunk in chunks])
    for chunk in chunks:
        db.session.delete(chunk)
    db.session.flush()


def delete_file_chunks(file_id: int) -> None:
    chunks = KnowledgeChunk.query.filter_by(file_id=file_id).all()
    delete_chunks(chunks)


def _create_chunks(
    *, project_id: int, source_type: str, source_id: int, source_hash: str,
    chunks: list[tuple[str, dict]], meeting_id: int | None = None, file_id: int | None = None,
) -> list[KnowledgeChunk]:
    objects = []
    for index, (chunk_text, locator) in enumerate(chunks):
        objects.append(KnowledgeChunk(
            project_id=project_id,
            source_type=source_type,
            source_id=source_id,
            meeting_id=meeting_id,
            file_id=file_id,
            chunk_index=index,
            text=chunk_text,
            locator_json=json.dumps(locator, ensure_ascii=False),
            text_hash=source_digest(chunk_text),
            source_hash=source_hash,
        ))
    embed_chunks(objects)
    sparse_chunks(objects)
    db.session.add_all(objects)
    db.session.flush()
    for chunk in objects:
        index_chunk_fts(chunk)
    return objects


def index_project_file(project_file: ProjectFile) -> ProjectFile:
    """Extract and index a project file. Errors are stored on the file row."""
    file_id = project_file.id
    ensure_fts_schema()
    project_file.status = "extracting"
    project_file.error_message = None
    db.session.commit()
    try:
        path = stored_file_path(project_file)
        if not path.exists():
            raise ValueError("The stored project file is missing.")
        data = path.read_bytes()
        if len(data) > MAX_PROJECT_FILE_BYTES:
            raise ValueError("File is larger than the 10 MB project-file limit.")
        text = extract_text(project_file.filename, data)
        chunks = chunk_source("file", text)
        if not chunks:
            raise ValueError("No readable text was found in this file.")
        project_file.status = "indexing"
        db.session.commit()
        delete_file_chunks(file_id)
        _create_chunks(
            project_id=project_file.project_id,
            source_type="file",
            source_id=file_id,
            source_hash=project_file.sha256,
            chunks=chunks,
            file_id=file_id,
        )
        project_file.status = "ready"
        project_file.indexed_at = utcnow()
        project_file.error_message = None
        db.session.commit()
    except Exception as exc:
        db.session.rollback()
        file = db.session.get(ProjectFile, file_id)
        if file is not None:
            file.status = "failed"
            file.error_message = str(exc)[:500]
            file.indexed_at = None
            db.session.commit()
        return file or project_file
    return project_file


def sync_project_meetings(project) -> None:
    """Keep linked meetings' transcripts and minutes in the project knowledge base."""
    from app.action_center import ProjectMeeting

    ensure_fts_schema()
    links = ProjectMeeting.query.filter_by(project_id=project.id).all()
    linked_ids = {link.meeting_id for link in links}
    source_types = ("meeting_transcript", "meeting_minutes")

    stale_query = KnowledgeChunk.query.filter(
        KnowledgeChunk.project_id == project.id,
        KnowledgeChunk.source_type.in_(source_types),
    )
    if linked_ids:
        stale_query = stale_query.filter(
            or_(KnowledgeChunk.meeting_id.is_(None), ~KnowledgeChunk.meeting_id.in_(linked_ids))
        )
    stale = stale_query.all()
    delete_chunks(stale)

    for link in links:
        meeting = link.meeting
        if meeting is None:
            continue
        for source_type, text in (
            ("meeting_transcript", meeting.transcript or ""),
            ("meeting_minutes", meeting.minutes_of_meeting or ""),
        ):
            existing = KnowledgeChunk.query.filter_by(
                project_id=project.id, source_type=source_type, source_id=meeting.id,
            ).order_by(KnowledgeChunk.chunk_index).all()
            if not (text or "").strip():
                delete_chunks(existing)
                continue
            source_hash = source_digest(text)
            if existing and existing[0].source_hash == source_hash:
                embed_chunks(existing, only_missing=True)
                sparse_chunks(existing, only_missing=True)
                continue
            delete_chunks(existing)
            chunks = chunk_source(source_type, text)
            if not chunks:
                continue
            _create_chunks(
                project_id=project.id,
                source_type=source_type,
                source_id=meeting.id,
                source_hash=source_hash,
                chunks=chunks,
                meeting_id=meeting.id,
            )
    db.session.commit()


def delete_project_file(project_file: ProjectFile) -> None:
    delete_file_chunks(project_file.id)
    path = stored_file_path(project_file)
    db.session.delete(project_file)
    db.session.commit()
    try:
        if path.exists():
            path.unlink()
    except OSError:
        pass
