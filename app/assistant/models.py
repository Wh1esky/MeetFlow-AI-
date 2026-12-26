"""Project files, indexed chunks and Assistant conversations."""
import json

from app.extensions import db
from app.models import utcnow


class ProjectFile(db.Model):
    __tablename__ = "project_file"

    id = db.Column(db.Integer, primary_key=True)
    project_id = db.Column(
        db.Integer, db.ForeignKey("project.id", ondelete="CASCADE"),
        nullable=False, index=True,
    )
    uploaded_by_id = db.Column(
        db.Integer, db.ForeignKey("users.id", ondelete="SET NULL"), nullable=True,
    )
    filename = db.Column(db.String(255), nullable=False)
    stored_filename = db.Column(db.String(255), nullable=False)
    mime_type = db.Column(db.String(120), nullable=True)
    file_size = db.Column(db.BigInteger, nullable=True)
    sha256 = db.Column(db.String(64), nullable=False, index=True)
    status = db.Column(db.String(20), nullable=False, default="pending", index=True)
    error_message = db.Column(db.Text, nullable=True)
    indexed_at = db.Column(db.DateTime, nullable=True)
    created_at = db.Column(db.DateTime, default=utcnow, index=True)

    project = db.relationship(
        "Project",
        backref=db.backref("files", cascade="all, delete-orphan", passive_deletes=True),
    )
    uploaded_by = db.relationship("User", lazy="select")
    chunks = db.relationship(
        "KnowledgeChunk", back_populates="file",
        cascade="all, delete-orphan", passive_deletes=True,
    )


class KnowledgeChunk(db.Model):
    __tablename__ = "knowledge_chunk"
    __table_args__ = (
        db.UniqueConstraint(
            "project_id", "source_type", "source_id", "chunk_index",
            name="uq_knowledge_chunk_source",
        ),
        db.Index("ix_knowledge_chunk_project_source", "project_id", "source_type", "source_id"),
    )

    id = db.Column(db.Integer, primary_key=True)
    project_id = db.Column(
        db.Integer, db.ForeignKey("project.id", ondelete="CASCADE"),
        nullable=False, index=True,
    )
    source_type = db.Column(db.String(24), nullable=False, index=True)
    source_id = db.Column(db.Integer, nullable=False, index=True)
    meeting_id = db.Column(
        db.Integer, db.ForeignKey("meetings.id", ondelete="CASCADE"), nullable=True, index=True,
    )
    file_id = db.Column(
        db.Integer, db.ForeignKey("project_file.id", ondelete="CASCADE"), nullable=True, index=True,
    )
    chunk_index = db.Column(db.Integer, nullable=False, default=0)
    text = db.Column(db.Text, nullable=False)
    locator_json = db.Column(db.Text, nullable=False, default="{}")
    text_hash = db.Column(db.String(64), nullable=False, index=True)
    source_hash = db.Column(db.String(64), nullable=False, default="", index=True)
    embedding = db.Column(db.LargeBinary, nullable=True)
    embedding_model = db.Column(db.String(120), nullable=True)
    sparse = db.Column(db.Text, nullable=True)
    sparse_model = db.Column(db.String(120), nullable=True)
    created_at = db.Column(db.DateTime, default=utcnow, index=True)

    file = db.relationship("ProjectFile", back_populates="chunks")
    meeting = db.relationship("Meeting", lazy="select")

    @property
    def locator(self) -> dict:
        try:
            value = json.loads(self.locator_json or "{}")
        except (TypeError, ValueError):
            return {}
        return value if isinstance(value, dict) else {}

    @property
    def embedding_vector(self) -> list[float] | None:
        if not self.embedding:
            return None
        try:
            value = json.loads(self.embedding.decode("utf-8"))
        except (AttributeError, UnicodeDecodeError, TypeError, ValueError):
            return None
        if not isinstance(value, list):
            return None
        try:
            return [float(item) for item in value]
        except (TypeError, ValueError):
            return None


class AssistantConversation(db.Model):
    __tablename__ = "assistant_conversation"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(
        db.Integer, db.ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True,
    )
    project_id = db.Column(
        db.Integer, db.ForeignKey("project.id", ondelete="CASCADE"), nullable=True, index=True,
    )
    meeting_id = db.Column(
        db.Integer, db.ForeignKey("meetings.id", ondelete="SET NULL"), nullable=True, index=True,
    )
    title = db.Column(db.String(200), nullable=False, default="New conversation")
    summary = db.Column(db.Text, nullable=True, default="")
    summarized_until_message_id = db.Column(db.Integer, nullable=True)
    summary_updated_at = db.Column(db.DateTime, nullable=True)
    created_at = db.Column(db.DateTime, default=utcnow, index=True)
    updated_at = db.Column(db.DateTime, default=utcnow, index=True)

    user = db.relationship("User", lazy="select")
    project = db.relationship("Project", lazy="select")
    meeting = db.relationship("Meeting", lazy="select")
    messages = db.relationship(
        "AssistantMessage", back_populates="conversation",
        cascade="all, delete-orphan", order_by="AssistantMessage.id",
    )


class AssistantMessage(db.Model):
    __tablename__ = "assistant_message"

    id = db.Column(db.Integer, primary_key=True)
    conversation_id = db.Column(
        db.Integer, db.ForeignKey("assistant_conversation.id", ondelete="CASCADE"),
        nullable=False, index=True,
    )
    role = db.Column(db.String(16), nullable=False)
    content = db.Column(db.Text, nullable=False, default="")
    tool_calls_json = db.Column(db.Text, nullable=False, default="[]")
    citations_json = db.Column(db.Text, nullable=False, default="{}")
    workflow_json = db.Column(db.Text, nullable=True, default="{}")
    created_at = db.Column(db.DateTime, default=utcnow, index=True)

    conversation = db.relationship("AssistantConversation", back_populates="messages")

    @property
    def citation_data(self) -> dict:
        try:
            value = json.loads(self.citations_json or "{}")
        except (TypeError, ValueError):
            return {"citations": [], "sources": []}
        if not isinstance(value, dict):
            return {"citations": [], "sources": []}
        value.setdefault("citations", [])
        value.setdefault("sources", [])
        return value

    @property
    def workflow_data(self) -> dict:
        try:
            value = json.loads(self.workflow_json or "{}")
        except (TypeError, ValueError):
            return {}
        return value if isinstance(value, dict) else {}


class AssistantProposal(db.Model):
    """A pending suggestion created by the Assistant; never auto-applied."""

    __tablename__ = "assistant_proposal"

    id = db.Column(db.Integer, primary_key=True)
    conversation_id = db.Column(
        db.Integer, db.ForeignKey("assistant_conversation.id", ondelete="SET NULL"), nullable=True,
    )
    project_id = db.Column(
        db.Integer, db.ForeignKey("project.id", ondelete="CASCADE"), nullable=False, index=True,
    )
    source_request_id = db.Column(db.String(64), nullable=True)
    meeting_id = db.Column(
        db.Integer, db.ForeignKey("meetings.id", ondelete="SET NULL"), nullable=True,
    )
    kind = db.Column(db.String(32), nullable=False)
    fingerprint = db.Column(db.String(64), nullable=True, index=True)
    payload_json = db.Column(db.Text, nullable=False, default="{}")
    sources_json = db.Column(db.Text, nullable=False, default="[]")
    status = db.Column(db.String(16), nullable=False, default="pending", index=True)
    decided_by_id = db.Column(
        db.Integer, db.ForeignKey("users.id", ondelete="SET NULL"), nullable=True,
    )
    decided_at = db.Column(db.DateTime, nullable=True)
    result_ref = db.Column(db.String(120), nullable=True)
    created_at = db.Column(db.DateTime, default=utcnow, index=True)

    conversation = db.relationship("AssistantConversation", lazy="select")
    project = db.relationship("Project", lazy="select")
    meeting = db.relationship("Meeting", lazy="select")
    decided_by = db.relationship("User", lazy="select")

    @property
    def payload(self) -> dict:
        try:
            value = json.loads(self.payload_json or "{}")
        except (TypeError, ValueError):
            return {}
        return value if isinstance(value, dict) else {}

    @property
    def data_sources(self) -> list:
        try:
            value = json.loads(self.sources_json or "[]")
        except (TypeError, ValueError):
            return []
        return value if isinstance(value, list) else []

    @property
    def kind_label(self) -> str:
        return {
            "new_task": "New task",
            "task_update": "Update task",
            "meeting_link": "Link meeting",
            "memory_write": "Memory update",
        }.get(self.kind, (self.kind or "Proposal").replace("_", " ").title())

    @property
    def display_title(self) -> str:
        payload = self.payload
        if self.kind == "new_task":
            return payload.get("title") or "New task"
        if self.kind == "task_update":
            return payload.get("task_title") or f"Task #{payload.get('task_id', '?')}"
        if self.kind == "meeting_link":
            return payload.get("meeting_title") or f"Meeting #{payload.get('meeting_id', '?')}"
        if self.kind == "memory_write":
            return (payload.get("content") or "Memory update")[:120]
        return self.kind_label

    @property
    def summary(self) -> str:
        payload = self.payload
        if self.kind == "new_task":
            parts = []
            if payload.get("owner"):
                parts.append(f"Owner: {payload['owner']}")
            if payload.get("duration_days"):
                duration = payload["duration_days"]
                label = "working day" if duration == 1 else "working days"
                parts.append(f"Duration: {duration} {label}")
            if payload.get("deadline_date"):
                parts.append(f"Deadline: {payload['deadline_date']}")
            return " · ".join(parts) or "No owner, duration or deadline specified."
        if self.kind == "task_update":
            labels = {
                "title": "Title",
                "owner": "Owner",
                "status": "Status",
                "deadline_date": "Deadline",
                "duration_days": "Duration",
            }
            changes = payload.get("changes") if isinstance(payload.get("changes"), dict) else {}
            parts = [
                f"{labels.get(key, key)}: {value if value not in (None, '') else 'empty'}"
                for key, value in changes.items()
            ]
            return " · ".join(parts) or "No changes specified."
        if self.kind == "meeting_link":
            return "Link this meeting to the project after you confirm."
        if self.kind == "memory_write":
            return "Save this to long-term project memory after you confirm."
        return ""
