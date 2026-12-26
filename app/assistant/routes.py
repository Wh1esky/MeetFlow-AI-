"""Routes for the Project Assistant and project file library."""
import asyncio
import json
from pathlib import Path

from flask import (
    abort, current_app, flash, g, jsonify, redirect, render_template, request,
    send_file, url_for,
)
from flask_login import current_user, login_required

from app import settings
from app.extensions import db
from app.models import Meeting, utcnow
from app.action_center import Project, ProjectMeeting
from app.assistant import assistant_bp
from app.assistant.orchestrator import run_assistant_agent
from app.assistant.agent.context import maybe_update_conversation_summary
from app.assistant.background import schedule_memory_extraction
from app.assistant.cancellation import RequestCancelled, request_cancel
from app.assistant.agent.memory import (
    clear_memory_namespace, delete_memory_file, list_memory_files, memory_namespace_prefix,
)
from app.assistant.indexing import (
    create_project_file, delete_project_file, index_project_file,
    stored_file_path, sync_project_meetings,
)
from app.assistant.models import (
    AssistantConversation, AssistantMessage, AssistantProposal, ProjectFile, KnowledgeChunk,
)
from app.assistant.proposals import apply_proposal, proposal_sources_valid
from app.assistant.text_extract import (
    MAX_PROJECT_FILE_BYTES, PROJECT_FILE_ACCEPT, PROJECT_FILE_EXTENSIONS,
    bytes_digest, extension_of, format_locator,
)

MAX_QUESTION_CHARS = 4000


def _accessible_projects():
    query = Project.query
    if not current_user.is_admin:
        query = query.filter(Project.user_id == current_user.id)
    return query.order_by(Project.name).all()


def _accessible_links():
    query = (
        ProjectMeeting.query
        .join(Project, ProjectMeeting.project_id == Project.id)
        .join(Meeting, ProjectMeeting.meeting_id == Meeting.id)
    )
    if not current_user.is_admin:
        query = query.filter(Project.user_id == current_user.id)
    return query.order_by(Meeting.title).all()


def _get_project(project_id: int) -> Project:
    query = Project.query.filter_by(id=project_id)
    if not current_user.is_admin:
        query = query.filter_by(user_id=current_user.id)
    project = query.first()
    if project is None:
        abort(404)
    return project


def _get_project_file(file_id: int) -> ProjectFile:
    project_file = db.session.get(ProjectFile, file_id)
    if project_file is None:
        abort(404)
    _get_project(project_file.project_id)
    return project_file


def _meeting_for_context(meeting_id: int) -> Meeting | None:
    meeting = db.session.get(Meeting, meeting_id)
    if meeting is None:
        return None
    if meeting.user_id != current_user.id and not current_user.is_admin:
        abort(404)
    return meeting


def _context_options() -> list[dict]:
    options = [
        {"value": f"project:{project.id}", "label": f"Project — {project.name}"}
        for project in _accessible_projects()
    ]
    for link in _accessible_links():
        meeting = link.meeting
        if meeting is None or link.project is None:
            continue
        options.append({
            "value": f"meeting:{meeting.id}",
            "label": f"Meeting — {meeting.title} ({link.project.name})",
        })
    return options


def _parse_context(value: str) -> tuple[Project, Meeting | None]:
    raw = (value or "").strip()
    kind, _, identifier = raw.partition(":")
    try:
        item_id = int(identifier)
    except ValueError as exc:
        raise ValueError("Choose a project or meeting context.") from exc
    if kind == "project":
        return _get_project(item_id), None
    if kind == "meeting":
        meeting = _meeting_for_context(item_id)
        if meeting is None:
            raise ValueError("That meeting does not exist.")
        link = ProjectMeeting.query.filter_by(meeting_id=meeting.id).first()
        if link is None or link.project is None:
            raise ValueError("Link this meeting to a project before asking about it.")
        return _get_project(link.project_id), meeting
    raise ValueError("Choose a project or meeting context.")


def _selected_context_from_args(options: list[dict]) -> str:
    project_id = request.args.get("project_id", type=int)
    meeting_id = request.args.get("meeting_id", type=int)
    allowed = {option["value"] for option in options}
    if meeting_id:
        candidate = f"meeting:{meeting_id}"
        if candidate in allowed:
            return candidate
    if project_id:
        candidate = f"project:{project_id}"
        if candidate in allowed:
            return candidate
    return ""


def _llm_ready() -> bool:
    snapshot = settings.snapshot()
    return bool((snapshot.get("llm_base_url") or "").strip() and (snapshot.get("llm_model") or "").strip())


def _dispatch_project_file_indexing(project_file: ProjectFile) -> bool:
    """Queue indexing when explicitly enabled; False asks the caller to index synchronously."""
    if not settings.get_bool("assistant_async_indexing"):
        return False
    try:
        from app.tasks.assistant import index_project_file_task
        index_project_file_task.delay(project_file.id)
        return True
    except Exception:
        current_app.logger.exception("Could not queue project-file indexing")
        return False


def _conversation_or_404(conversation_id: int) -> AssistantConversation:
    conversation = AssistantConversation.query.filter_by(
        id=conversation_id, user_id=current_user.id,
    ).first()
    if conversation is None:
        abort(404)
    return conversation


def _conversation_context(conversation: AssistantConversation) -> str:
    project = conversation.project
    meeting = conversation.meeting
    if meeting is not None:
        return f"Meeting — {meeting.title}" + (f" ({project.name})" if project else "")
    if project is not None:
        return f"Project — {project.name}"
    return "No context"


def _proposal_or_404(proposal_id: int) -> AssistantProposal:
    proposal = db.session.get(AssistantProposal, proposal_id)
    if proposal is None:
        abort(404)
    _get_project(proposal.project_id)
    return proposal


def _proposal_redirect(proposal: AssistantProposal):
    if proposal.conversation_id:
        return url_for("assistant.index", conversation=proposal.conversation_id)
    return url_for("assistant.index", project_id=proposal.project_id)


@assistant_bp.route("")
@assistant_bp.route("/")
@login_required
def index():
    conversation_id = request.args.get("conversation", type=int)
    if conversation_id:
        conversation = _conversation_or_404(conversation_id)
        latest_sources = []
        for message in reversed(conversation.messages):
            if message.role == "assistant":
                latest_sources = message.citation_data.get("sources", [])
                break
        proposals = (
            AssistantProposal.query
            .filter_by(conversation_id=conversation.id)
            .order_by(AssistantProposal.id.desc())
            .limit(20)
            .all()
        )
        proposals.sort(key=lambda item: (0 if item.status == "pending" else 1, -item.id))
        return render_template(
            "assistant/index.html",
            conversation=conversation,
            context_label=_conversation_context(conversation),
            messages=conversation.messages,
            latest_sources=latest_sources,
            proposals=proposals,
            llm_ready=_llm_ready(),
        )
    options = _context_options()
    recent = (
        AssistantConversation.query
        .filter_by(user_id=current_user.id)
        .order_by(AssistantConversation.updated_at.desc(), AssistantConversation.id.desc())
        .limit(8)
        .all()
    )
    return render_template(
        "assistant/index.html",
        conversation=None,
        context_options=options,
        selected_context=_selected_context_from_args(options),
        recent_conversations=recent,
        proposals=[],
        llm_ready=_llm_ready(),
    )


@assistant_bp.route("/ask", methods=["POST"])
@login_required
def ask():
    conversation_id = request.form.get("conversation_id", type=int)
    conversation = _conversation_or_404(conversation_id) if conversation_id else None
    question = (request.form.get("question") or "").strip()[:MAX_QUESTION_CHARS]
    if not question:
        flash("Enter a question for the assistant.", "error")
        target = url_for("assistant.index", conversation=conversation.id) if conversation else url_for("assistant.index")
        return redirect(target)

    project = None
    meeting = None
    context_value = request.form.get("context", "")
    if conversation is not None:
        project = conversation.project
        meeting = conversation.meeting
        if project is None:
            flash("This conversation's project no longer exists.", "error")
            return redirect(url_for("assistant.index"))
    else:
        try:
            project, meeting = _parse_context(context_value)
        except ValueError as exc:
            flash(str(exc), "error")
            return redirect(url_for("assistant.index"))

    was_new = False
    try:
        sync_project_meetings(project)
        if conversation is None:
            conversation = AssistantConversation(
                user_id=current_user.id,
                project_id=project.id,
                meeting_id=meeting.id if meeting is not None else None,
                title=question[:200],
            )
            db.session.add(conversation)
            # Proposal tools need the conversation id before the agent run starts.
            db.session.commit()
            was_new = True
        result = run_assistant_agent(
            project_id=project.id,
            meeting_id=meeting.id if meeting is not None else None,
            conversation_id=conversation.id,
            user_id=current_user.id,
            question=question,
            request_id=getattr(g, "request_id", ""),
        )
    except Exception as exc:
        db.session.rollback()
        if isinstance(exc, RequestCancelled):
            flash("Assistant request cancelled.", "info")
        else:
            current_app.logger.exception("Assistant request failed")
            flash(str(exc), "error")
        if was_new and conversation is not None:
            existing = db.session.get(AssistantConversation, conversation.id)
            has_proposal = (
                AssistantProposal.query.filter_by(conversation_id=existing.id).first()
                if existing is not None else None
            )
            if existing is not None and not existing.messages and has_proposal is None:
                db.session.delete(existing)
                db.session.commit()
                conversation = None
            elif existing is not None:
                conversation = existing
        if conversation is not None:
            return redirect(url_for("assistant.index", conversation=conversation.id))
        redirect_args = {"project_id": project.id}
        if meeting is not None:
            redirect_args["meeting_id"] = meeting.id
        return redirect(url_for("assistant.index", **redirect_args))

    try:
        conversation = db.session.get(AssistantConversation, conversation.id)
        db.session.add(AssistantMessage(
            conversation_id=conversation.id,
            role="user",
            content=question,
            tool_calls_json="[]",
            citations_json="{}",
            workflow_json="{}",
        ))
        db.session.add(AssistantMessage(
            conversation_id=conversation.id,
            role="assistant",
            content=result["answer"],
            tool_calls_json=json.dumps(
                result.get("tool_calls", []), ensure_ascii=False, default=str,
            ),
            citations_json=json.dumps(
                {"citations": result.get("citations", []), "sources": result.get("sources", [])},
                ensure_ascii=False, default=str,
            ),
            workflow_json=json.dumps(
                result.get("workflow") or {}, ensure_ascii=False, default=str,
            ),
        ))
        conversation.updated_at = utcnow()
        db.session.commit()
    except Exception as exc:
        db.session.rollback()
        flash(f"Could not save the assistant conversation: {exc}", "error")
        if conversation is not None:
            return redirect(url_for("assistant.index", conversation=conversation.id))
        return redirect(url_for("assistant.index"))

    try:
        maybe_update_conversation_summary(conversation.id)
    except Exception:  # context compression must never break a completed turn
        current_app.logger.exception("Assistant conversation summary update failed")
    try:
        schedule_memory_extraction(
            current_app._get_current_object(), conversation.id, question,
        )
    except Exception:  # optional background side effect
        current_app.logger.exception("Could not schedule memory extraction")

    return redirect(url_for("assistant.index", conversation=conversation.id))


@assistant_bp.route("/requests/<request_id>/cancel", methods=["POST"])
@login_required
def cancel_request(request_id: str):
    """Request cooperative cancellation of an in-flight Assistant turn."""
    cancelled = request_cancel(
        request_id, current_user.id, is_admin=bool(current_user.is_admin),
    )
    return jsonify({"request_id": request_id, "cancelled": cancelled}), (
        200 if cancelled else 404
    )


@assistant_bp.route("/proposals/<int:proposal_id>/accept", methods=["POST"])
@login_required
def accept_proposal(proposal_id: int):
    proposal = _proposal_or_404(proposal_id)
    target = _proposal_redirect(proposal)
    if proposal.status != "pending":
        flash("This proposal has already been decided.", "info")
        return redirect(target)
    project = _get_project(proposal.project_id)
    if not proposal_sources_valid(proposal, project):
        proposal.status = "invalidated"
        proposal.decided_by_id = current_user.id
        proposal.decided_at = utcnow()
        if proposal.conversation is not None:
            proposal.conversation.updated_at = utcnow()
        db.session.commit()
        flash(
            "The evidence behind this proposal is no longer available, so it was invalidated. "
            "Ask the Assistant again for a fresh proposal.",
            "error",
        )
        return redirect(target)
    recalculate = bool(request.form.get("recalculate"))
    try:
        message, result_ref = apply_proposal(
            project, proposal, current_user.id, recalculate=recalculate,
        )
    except ValueError as exc:
        db.session.rollback()
        flash(str(exc), "error")
        return redirect(target)
    except Exception:
        db.session.rollback()
        current_app.logger.exception("Assistant proposal accept failed")
        flash("Could not apply this proposal.", "error")
        return redirect(target)
    proposal.status = "accepted"
    proposal.decided_by_id = current_user.id
    proposal.decided_at = utcnow()
    proposal.result_ref = result_ref
    if proposal.conversation is not None:
        proposal.conversation.updated_at = utcnow()
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        current_app.logger.exception("Assistant proposal accept could not be saved")
        flash("Could not save the accepted proposal.", "error")
        return redirect(target)
    flash(message, "success")
    return redirect(target)


@assistant_bp.route("/proposals/<int:proposal_id>/reject", methods=["POST"])
@login_required
def reject_proposal(proposal_id: int):
    proposal = _proposal_or_404(proposal_id)
    target = _proposal_redirect(proposal)
    if proposal.status != "pending":
        flash("This proposal has already been decided.", "info")
        return redirect(target)
    proposal.status = "rejected"
    proposal.decided_by_id = current_user.id
    proposal.decided_at = utcnow()
    if proposal.conversation is not None:
        proposal.conversation.updated_at = utcnow()
    db.session.commit()
    flash("Proposal rejected. No project data was changed.", "info")
    return redirect(target)


@assistant_bp.route("/project/<int:project_id>/memory")
@login_required
def project_memory(project_id: int):
    project = _get_project(project_id)
    prefix = memory_namespace_prefix(current_user.id, project.id)
    try:
        files = asyncio.run(list_memory_files(
            current_app.config["DATA_DIR"], current_user.id, project.id,
        ))
    except Exception:
        current_app.logger.exception("Could not read project memory")
        files = []
        flash("Could not read project memory.", "error")
    for item in files:
        item["display_path"] = item["path"].removeprefix(prefix)
    return render_template(
        "assistant/memory.html",
        project=project,
        files=files,
    )


@assistant_bp.route("/project/<int:project_id>/memory/delete", methods=["POST"])
@login_required
def delete_project_memory(project_id: int):
    project = _get_project(project_id)
    data_dir = current_app.config["DATA_DIR"]
    if request.form.get("clear_all"):
        try:
            deleted = asyncio.run(clear_memory_namespace(
                data_dir, current_user.id, project.id,
            ))
            current_app.logger.info(
                "Cleared %s assistant memory file(s) for user=%s project=%s",
                deleted, current_user.id, project.id,
            )
            flash(f"Cleared {deleted} project memory file{'s' if deleted != 1 else ''}.", "success")
        except Exception:
            current_app.logger.exception("Could not clear project memory")
            flash("Could not clear project memory.", "error")
        return redirect(url_for("assistant.project_memory", project_id=project.id))

    path = (request.form.get("path") or "").strip()
    if not path:
        flash("Choose a memory file to delete.", "error")
        return redirect(url_for("assistant.project_memory", project_id=project.id))
    try:
        deleted = asyncio.run(delete_memory_file(
            data_dir, current_user.id, project.id, path,
        ))
    except Exception:
        current_app.logger.exception("Could not delete project memory file")
        flash("Could not delete that memory file.", "error")
        return redirect(url_for("assistant.project_memory", project_id=project.id))
    if deleted:
        current_app.logger.info(
            "Deleted assistant memory file user=%s project=%s path=%s",
            current_user.id, project.id, path,
        )
        flash("Memory file deleted.", "success")
    else:
        flash("That memory file was not found.", "error")
    return redirect(url_for("assistant.project_memory", project_id=project.id))


@assistant_bp.route("/project/<int:project_id>/files", methods=["GET"])
@login_required
def project_files(project_id: int):
    project = _get_project(project_id)
    files = (
        ProjectFile.query
        .filter_by(project_id=project.id)
        .order_by(ProjectFile.created_at.desc(), ProjectFile.id.desc())
        .all()
    )
    return render_template(
        "assistant/files.html",
        project=project,
        files=files,
        accept=PROJECT_FILE_ACCEPT,
        max_mb=MAX_PROJECT_FILE_BYTES // (1024 * 1024),
        embedding_enabled=settings.get_bool("embedding_enabled"),
    )


@assistant_bp.route("/project/<int:project_id>/files", methods=["POST"])
@login_required
def upload_project_file(project_id: int):
    project = _get_project(project_id)
    upload = request.files.get("file")
    if upload is None or not upload.filename:
        flash("Choose a file to upload.", "error")
        return redirect(url_for("assistant.project_files", project_id=project.id))
    filename = (Path(upload.filename).name or "project-file")[:255]
    if extension_of(filename) not in PROJECT_FILE_EXTENSIONS:
        flash(
            "Unsupported project file type. Upload TXT, Markdown, CSV, JSON or DOCX.",
            "error",
        )
        return redirect(url_for("assistant.project_files", project_id=project.id))
    data = upload.read(MAX_PROJECT_FILE_BYTES + 1)
    if not data:
        flash("The uploaded file is empty.", "error")
        return redirect(url_for("assistant.project_files", project_id=project.id))
    if len(data) > MAX_PROJECT_FILE_BYTES:
        flash("Project files are limited to 10 MB.", "error")
        return redirect(url_for("assistant.project_files", project_id=project.id))
    digest = bytes_digest(data)
    existing = ProjectFile.query.filter_by(project_id=project.id, sha256=digest).first()
    if existing is not None:
        flash("That file is already in this project.", "info")
        return redirect(url_for("assistant.file_detail", file_id=existing.id))
    try:
        project_file = create_project_file(project, filename, data, current_user.id)
    except (OSError, ValueError) as exc:
        flash(str(exc), "error")
        return redirect(url_for("assistant.project_files", project_id=project.id))
    if _dispatch_project_file_indexing(project_file):
        flash(f'"{filename}" uploaded and queued for indexing.', "info")
        return redirect(url_for("assistant.file_detail", file_id=project_file.id))
    project_file = index_project_file(project_file)
    if project_file.status == "ready":
        flash(f'"{filename}" indexed: {len(project_file.chunks)} chunks.', "success")
    else:
        flash(
            f'"{filename}" was uploaded but could not be indexed: '
            f'{project_file.error_message or "unknown error"}',
            "error",
        )
    return redirect(url_for("assistant.file_detail", file_id=project_file.id))


@assistant_bp.route("/files/<int:file_id>")
@login_required
def file_detail(file_id: int):
    project_file = _get_project_file(file_id)
    project = _get_project(project_file.project_id)
    chunks = (
        KnowledgeChunk.query
        .filter_by(file_id=project_file.id)
        .order_by(KnowledgeChunk.chunk_index)
        .all()
    )
    chunk_labels = {
        chunk.id: format_locator(chunk.source_type, chunk.locator) or f"part {chunk.chunk_index + 1}"
        for chunk in chunks
    }
    return render_template(
        "assistant/file_detail.html",
        project=project,
        file=project_file,
        chunks=chunks,
        chunk_labels=chunk_labels,
    )


@assistant_bp.route("/files/<int:file_id>/download")
@login_required
def download_project_file(file_id: int):
    project_file = _get_project_file(file_id)
    path = stored_file_path(project_file)
    if not path.exists():
        abort(404)
    return send_file(path, as_attachment=True, download_name=project_file.filename)


@assistant_bp.route("/files/<int:file_id>/delete", methods=["POST"])
@login_required
def delete_project_file_route(file_id: int):
    project_file = _get_project_file(file_id)
    project_id = project_file.project_id
    filename = project_file.filename
    delete_project_file(project_file)
    flash(f'"{filename}" deleted from the project.', "success")
    return redirect(url_for("assistant.project_files", project_id=project_id))


@assistant_bp.route("/files/<int:file_id>/reindex", methods=["POST"])
@login_required
def reindex_project_file(file_id: int):
    project_file = _get_project_file(file_id)
    if settings.get_bool("assistant_async_indexing"):
        project_file.status = "pending"
        project_file.error_message = None
        project_file.indexed_at = None
        db.session.commit()
        if _dispatch_project_file_indexing(project_file):
            flash(f'"{project_file.filename}" queued for reindexing.', "info")
            return redirect(url_for("assistant.file_detail", file_id=project_file.id))
    project_file = index_project_file(project_file)
    if project_file.status == "ready":
        flash(f'"{project_file.filename}" reindexed.', "success")
    else:
        flash(
            f'Could not reindex "{project_file.filename}": '
            f'{project_file.error_message or "unknown error"}',
            "error",
        )
    return redirect(url_for("assistant.file_detail", file_id=project_file.id))


@assistant_bp.route("/project/<int:project_id>/embeddings", methods=["POST"])
@login_required
def index_project_embeddings(project_id: int):
    project = _get_project(project_id)
    if not settings.get_bool("embedding_enabled"):
        flash("Semantic search is disabled in Assistant settings.", "info")
        return redirect(url_for("assistant.project_files", project_id=project.id))
    from app.assistant.embeddings import backfill_project_embeddings

    embedded = backfill_project_embeddings(project.id)
    if embedded:
        flash(f"Embedded {embedded} chunk(s) for semantic search.", "success")
    else:
        flash(
            "No chunks needed embedding, or the embedding endpoint was unavailable. "
            "FTS5 search remains active.",
            "info",
        )
    return redirect(url_for("assistant.project_files", project_id=project.id))
