import io
import json
from datetime import date

from app import settings
from app.action_center import Project, ProjectMeeting, ProjectTask
from app.assistant.indexing import sync_project_meetings
from app.assistant.models import (
    AssistantConversation, AssistantProposal, KnowledgeChunk, ProjectFile,
)
from app.assistant.retrieval import search_chunks
from app.assistant.tools import execute_tool
from app.extensions import db
from app.models import Meeting, User


def _project(admin, name="Assistant project"):
    project = Project(
        user_id=admin.id, name=name, start_date=date(2026, 12, 21),
        working_days="1,2,3,4,5",
    )
    db.session.add(project)
    db.session.commit()
    return project


def _upload(client, project, filename, content):
    return client.post(
        f"/assistant/project/{project.id}/files",
        data={"file": (io.BytesIO(content.encode("utf-8")), filename)},
        content_type="multipart/form-data",
    )


def _insert_proposal(project, kind, payload, sources=None):
    conversation = AssistantConversation(
        user_id=project.user_id, project_id=project.id, title="Proposal test",
    )
    db.session.add(conversation)
    db.session.flush()
    proposal = AssistantProposal(
        conversation_id=conversation.id,
        project_id=project.id,
        kind=kind,
        payload_json=json.dumps(payload, ensure_ascii=False),
        sources_json=json.dumps(sources or [], ensure_ascii=False),
    )
    db.session.add(proposal)
    db.session.commit()
    return proposal




def test_project_file_upload_indexes_and_searches(signed_in, admin):
    project = _project(admin)
    content = "获奖名单按评论区截图和答题情况确定。\nFAQ 初稿下周讨论。"

    response = _upload(signed_in, project, "FAQ.md", content)

    assert response.status_code == 302
    project_file = ProjectFile.query.filter_by(project_id=project.id).one()
    assert project_file.status == "ready"
    assert project_file.filename == "FAQ.md"
    assert len(project_file.chunks) >= 1
    hits = search_chunks(project.id, "获奖名单")
    assert hits
    assert "获奖名单" in hits[0].text

    detail = signed_in.get(f"/assistant/files/{project_file.id}")
    assert detail.status_code == 200
    assert "FAQ.md" in detail.get_data(as_text=True)


def test_duplicate_project_file_is_rejected(signed_in, admin):
    project = _project(admin)
    content = "The same content."
    _upload(signed_in, project, "one.md", content)
    response = _upload(signed_in, project, "two.md", content)
    assert response.status_code == 302
    assert ProjectFile.query.filter_by(project_id=project.id).count() == 1
    assert KnowledgeChunk.query.filter_by(project_id=project.id).count() >= 1


def test_deleting_project_file_removes_chunks(signed_in, admin):
    project = _project(admin)
    _upload(signed_in, project, "notes.md", "Budget notes for the kickoff event.")
    project_file = ProjectFile.query.filter_by(project_id=project.id).one()
    assert search_chunks(project.id, "Budget")

    response = signed_in.post(f"/assistant/files/{project_file.id}/delete")

    assert response.status_code == 302
    assert db.session.get(ProjectFile, project_file.id) is None
    assert KnowledgeChunk.query.filter_by(project_id=project.id).count() == 0
    assert search_chunks(project.id, "Budget") == []


def test_project_meeting_transcript_is_indexed(signed_in, admin):
    project = _project(admin)
    meeting = Meeting(
        user_id=admin.id, title="Kickoff", original_filename="kickoff.txt",
        stored_filename="kickoff.txt", status="completed",
        transcript="[09:06] 王小明：获奖名单今天下班前发到群里。",
        minutes_of_meeting="## 行动项\n同步获奖名单到活动群。",
    )
    db.session.add(meeting)
    db.session.commit()
    signed_in.post(
        f"/actions/project/{project.id}/meetings",
        data={"meeting_id": str(meeting.id), "confirm": "1"},
    )

    sync_project_meetings(project)

    chunks = KnowledgeChunk.query.filter_by(project_id=project.id, meeting_id=meeting.id).all()
    assert {chunk.source_type for chunk in chunks} == {"meeting_transcript", "meeting_minutes"}
    hits = search_chunks(project.id, "获奖名单")
    assert hits
    assert any(hit.meeting_id == meeting.id for hit in hits)






def test_assistant_context_cannot_escape_project_permissions(admin, signed_in):
    project = _project(admin)
    _upload(signed_in, project, "private.md", "private project notes")
    member = User(username="member2", email="member2@example.com", role="user", is_active=True)
    member.set_password("supersecret")
    db.session.add(member)
    db.session.commit()
    client = signed_in
    client.get("/auth/logout")
    client.post("/auth/login", data={"username": "member2", "password": "supersecret"})

    page = client.get("/assistant/")
    assert page.status_code == 200
    assert "private project notes" not in page.get_data(as_text=True)
    assert client.get(f"/assistant/project/{project.id}/files").status_code == 404
    assert client.get(f"/assistant/project/{project.id}/memory").status_code == 404
    assert client.post(
        f"/actions/project/{project.id}/delete",
        data={"confirm_name": project.name},
    ).status_code == 404
    assert client.post(
        f"/assistant/project/{project.id}/memory/delete",
        data={"clear_all": "1"},
    ).status_code == 404
    response = client.post(
        "/assistant/ask",
        data={"context": f"project:{project.id}", "question": "What is in the project?"},
    )
    assert response.status_code == 404




def test_rejecting_proposal_leaves_project_unchanged(signed_in, admin):
    project = _project(admin)
    proposal = _insert_proposal(project, "new_task", {"title": "Do not create"})

    response = signed_in.post(f"/assistant/proposals/{proposal.id}/reject")

    assert response.status_code == 302
    proposal = db.session.get(AssistantProposal, proposal.id)
    assert proposal.status == "rejected"
    assert proposal.decided_at is not None
    assert ProjectTask.query.filter_by(project_id=project.id).count() == 0


def test_task_update_proposal_updates_task(signed_in, admin):
    project = _project(admin)
    task = ProjectTask(
        project_id=project.id, title="旧标题", owner=None, duration_days=1,
        status="pending", confirmed=True,
    )
    db.session.add(task)
    db.session.commit()
    proposal = _insert_proposal(project, "task_update", {
        "task_id": task.id,
        "task_title": task.title,
        "changes": {"owner": "王小明", "status": "in_progress", "duration_days": 3},
    })

    response = signed_in.post(
        f"/assistant/proposals/{proposal.id}/accept", data={"recalculate": "1"},
    )

    assert response.status_code == 302
    task = db.session.get(ProjectTask, task.id)
    assert task.owner == "王小明"
    assert task.status == "in_progress"
    assert task.duration_days == 3
    assert db.session.get(AssistantProposal, proposal.id).status == "accepted"


def test_meeting_link_proposal_links_meeting(signed_in, admin):
    project = _project(admin)
    meeting = Meeting(
        user_id=admin.id, title="客户沟通", original_filename="client.txt",
        stored_filename="client.txt", status="completed",
        transcript="[10:00] 客户确认下周三前提交方案。",
    )
    db.session.add(meeting)
    db.session.commit()
    proposal = _insert_proposal(project, "meeting_link", {
        "meeting_id": meeting.id,
        "meeting_title": meeting.title,
    })

    response = signed_in.post(f"/assistant/proposals/{proposal.id}/accept")

    assert response.status_code == 302
    assert ProjectMeeting.query.filter_by(
        project_id=project.id, meeting_id=meeting.id,
    ).count() == 1
    assert db.session.get(AssistantProposal, proposal.id).status == "accepted"


def test_proposal_is_invalidated_when_its_source_disappears(signed_in, admin):
    project = _project(admin)
    _upload(signed_in, project, "source.md", "Supporting detail for a proposal.")
    project_file = ProjectFile.query.filter_by(project_id=project.id).one()
    chunk = project_file.chunks[0]
    proposal = _insert_proposal(
        project, "new_task", {"title": "Should not be created"},
        sources=[{
            "title": project_file.filename,
            "excerpt": chunk.text[:100],
            "target": {
                "type": "chunk", "source_type": "file",
                "chunk_id": chunk.id, "file_id": project_file.id,
            },
        }],
    )

    signed_in.post(f"/assistant/files/{project_file.id}/delete")
    response = signed_in.post(f"/assistant/proposals/{proposal.id}/accept")

    assert response.status_code == 302
    assert db.session.get(AssistantProposal, proposal.id).status == "invalidated"
    assert ProjectTask.query.filter_by(project_id=project.id).count() == 0


def test_schedule_what_if_does_not_change_task_dates(admin):
    project = _project(admin)
    task = ProjectTask(
        project_id=project.id, title="物料准备", owner="王小明", duration_days=2,
        status="pending", confirmed=True,
    )
    db.session.add(task)
    db.session.commit()

    result = execute_tool(
        "simulate_schedule", {"task_id": task.id, "duration_days": 4}, project,
    )

    assert result["ok"] is True
    assert result["data"]["note"] == "Simulation only. No dates were saved."
    changed = result["data"]["changed_tasks"]
    assert changed
    assert changed[0]["after"]["due_date"] is not None
    task = db.session.get(ProjectTask, task.id)
    assert task.duration_days == 2
    assert task.start_date is None
    assert task.due_date is None


def test_hybrid_search_uses_embeddings_when_enabled(signed_in, admin, monkeypatch):
    settings.save({
        "embedding_enabled": "true",
        "embedding_base_url": "http://127.0.0.1:9/v1",
        "embedding_model": "fake-embed",
    })

    class FakeEmbeddingClient:
        model = "fake-embed"

        def embed(self, texts):
            return [
                [1.0, 0.0, 0.0] if ("语义" in text or "zzz" in text) else [0.0, 1.0, 0.0]
                for text in texts
            ]

    monkeypatch.setattr(
        "app.assistant.embeddings.get_embedding_client",
        lambda config: FakeEmbeddingClient(),
    )
    project = _project(admin)
    _upload(signed_in, project, "match.md", "语义相关资料")
    _upload(signed_in, project, "other.md", "其他普通资料")

    chunks = KnowledgeChunk.query.filter_by(project_id=project.id).all()
    assert chunks
    assert all(chunk.embedding for chunk in chunks)
    assert {chunk.embedding_model for chunk in chunks} == {"fake-embed"}
    hits = search_chunks(project.id, "zzz")
    assert hits
    assert hits[0].file.filename == "match.md"


def test_embedding_failure_falls_back_to_fts(signed_in, admin, monkeypatch):
    settings.save({
        "embedding_enabled": "true",
        "embedding_model": "fake-embed",
    })

    class BrokenEmbeddingClient:
        model = "fake-embed"

        def embed(self, texts):
            raise RuntimeError("embedding service unavailable")

    monkeypatch.setattr(
        "app.assistant.embeddings.get_embedding_client",
        lambda config: BrokenEmbeddingClient(),
    )
    project = _project(admin)
    response = _upload(signed_in, project, "fallback.md", "Keyword fallback still works.")

    assert response.status_code == 302
    project_file = ProjectFile.query.filter_by(project_id=project.id).one()
    assert project_file.status == "ready"
    assert all(chunk.embedding is None for chunk in project_file.chunks)
    assert search_chunks(project.id, "fallback")


def test_existing_chunks_can_be_backfilled_with_embeddings(signed_in, admin, monkeypatch):
    project = _project(admin)
    _upload(signed_in, project, "backfill.md", "Existing content that needs embeddings.")
    project_file = ProjectFile.query.filter_by(project_id=project.id).one()
    assert all(chunk.embedding is None for chunk in project_file.chunks)
    settings.save({
        "embedding_enabled": "true",
        "embedding_model": "fake-embed",
    })

    class FakeEmbeddingClient:
        model = "fake-embed"

        def embed(self, texts):
            return [[0.5, 0.5] for _ in texts]

    monkeypatch.setattr(
        "app.assistant.embeddings.get_embedding_client",
        lambda config: FakeEmbeddingClient(),
    )
    response = signed_in.post(f"/assistant/project/{project.id}/embeddings")

    assert response.status_code == 302
    assert all(
        chunk.embedding and chunk.embedding_model == "fake-embed"
        for chunk in KnowledgeChunk.query.filter_by(project_id=project.id).all()
    )


def test_async_indexing_queues_the_celery_task(signed_in, admin, monkeypatch):
    from app.tasks.assistant import index_project_file_task

    settings.save({"assistant_async_indexing": "true"})
    queued = []
    monkeypatch.setattr(index_project_file_task, "delay", lambda file_id: queued.append(file_id))
    project = _project(admin)

    response = _upload(signed_in, project, "queued.md", "Queued content for background indexing.")

    assert response.status_code == 302
    project_file = ProjectFile.query.filter_by(project_id=project.id).one()
    assert project_file.status == "pending"
    assert queued == [project_file.id]
    assert KnowledgeChunk.query.filter_by(file_id=project_file.id).count() == 0




def test_corrupt_docx_is_marked_failed(signed_in, admin):
    project = _project(admin)
    response = _upload(signed_in, project, "broken.docx", "this is not a zip archive")

    assert response.status_code == 302
    project_file = ProjectFile.query.filter_by(project_id=project.id).one()
    assert project_file.status == "failed"
    assert project_file.error_message
    assert KnowledgeChunk.query.filter_by(file_id=project_file.id).count() == 0




def test_unlinking_a_meeting_removes_its_chunks(admin):
    project = _project(admin)
    meeting = Meeting(
        user_id=admin.id, title="Unlink check", original_filename="unlink.txt",
        stored_filename="unlink.txt", status="completed",
        transcript="[09:00] 这是一段会被解绑的会议转写。",
        minutes_of_meeting="## 行动项\n同步资料。",
    )
    db.session.add(meeting)
    db.session.commit()
    link = ProjectMeeting(
        project_id=project.id, meeting_id=meeting.id, confirmed_by_id=admin.id,
    )
    db.session.add(link)
    db.session.commit()
    sync_project_meetings(project)
    assert KnowledgeChunk.query.filter_by(
        project_id=project.id, meeting_id=meeting.id,
    ).count() > 0

    db.session.delete(link)
    db.session.commit()
    sync_project_meetings(project)

    assert KnowledgeChunk.query.filter_by(
        project_id=project.id, meeting_id=meeting.id,
    ).count() == 0
