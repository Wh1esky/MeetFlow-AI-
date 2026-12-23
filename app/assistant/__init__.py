"""Project Assistant: file knowledge, PydanticAI agent, proposals and memory."""
from flask import Blueprint

assistant_bp = Blueprint("assistant", __name__, url_prefix="/assistant")

from app.assistant import models  # noqa: E402,F401  (registers tables)
from app.assistant import routes  # noqa: E402,F401
