"""Extract text from project files and split project sources into chunks."""
import hashlib
import io
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree

MAX_PROJECT_FILE_BYTES = 10 * 1024 * 1024
PROJECT_FILE_EXTENSIONS = (".txt", ".md", ".markdown", ".csv", ".json", ".docx")
PROJECT_FILE_ACCEPT = ",".join(PROJECT_FILE_EXTENSIONS)

_TIMESTAMP_RE = re.compile(r"\[?(\d{1,2}:\d{2}(?::\d{2})?)\]?")
_DOCX_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def extension_of(filename: str) -> str:
    return Path(filename or "").suffix.lower()


def decode_text(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def extract_text(filename: str, data: bytes) -> str:
    if len(data) > MAX_PROJECT_FILE_BYTES:
        raise ValueError("File is larger than the 10 MB project-file limit.")
    ext = extension_of(filename)
    if ext == ".docx":
        text = _extract_docx(data)
    elif ext in {".txt", ".md", ".markdown", ".csv", ".json"}:
        text = decode_text(data)
    else:
        raise ValueError(f"Unsupported project file type: {ext or 'unknown'}.")
    text = _normalise(text)
    if not text:
        raise ValueError("No readable text was found in this file.")
    return text


def _extract_docx(data: bytes) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            document = archive.read("word/document.xml")
    except (KeyError, zipfile.BadZipFile) as exc:
        raise ValueError("Could not read the DOCX file.") from exc
    try:
        root = ElementTree.fromstring(document)
    except ElementTree.ParseError as exc:
        raise ValueError("Could not read the DOCX document XML.") from exc
    paragraphs = []
    for paragraph in root.iter(f"{_DOCX_NS}p"):
        text = "".join(node.text or "" for node in paragraph.iter(f"{_DOCX_NS}t"))
        if text.strip():
            paragraphs.append(text.strip())
    return "\n".join(paragraphs)


def _normalise(text: str) -> str:
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u200b", "").replace("\ufeff", "")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def source_digest(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def bytes_digest(data: bytes) -> str:
    return hashlib.sha256(data or b"").hexdigest()


def chunk_source(source_type: str, text: str, max_chars: int = 900) -> list[tuple[str, dict]]:
    """Split a source into retrievable chunks with a human-usable locator."""
    text = _normalise(text)
    if not text:
        return []
    lines = text.split("\n")
    chunks: list[tuple[str, dict]] = []
    current: list[str] = []
    current_chars = 0
    start_line = None
    end_line = None
    heading = None
    chunk_heading = None

    def flush() -> None:
        nonlocal current, current_chars, start_line, end_line, chunk_heading
        if not current:
            return
        chunk = "\n".join(current).strip()
        if chunk:
            locator: dict = {
                "kind": source_type,
                "line_start": start_line,
                "line_end": end_line,
            }
            if source_type == "meeting_transcript":
                match = _TIMESTAMP_RE.search(chunk)
                if match:
                    locator["timestamp"] = match.group(1)
            if source_type == "meeting_minutes" and chunk_heading:
                locator["heading"] = chunk_heading
            chunks.append((chunk, locator))
        current = []
        current_chars = 0
        start_line = None
        end_line = None
        chunk_heading = None

    for number, line in enumerate(lines, start=1):
        stripped = line.strip()
        if source_type == "meeting_minutes" and stripped.startswith("#"):
            if current:
                flush()
            heading = stripped.lstrip("#").strip() or None
        if not stripped:
            if current and current_chars + 1 <= max_chars:
                current.append("")
                current_chars += 1
                end_line = number
            continue
        if source_type == "meeting_minutes" and current and heading and chunk_heading != heading:
            flush()
        segments = [stripped] if len(stripped) <= max_chars else [
            stripped[index:index + max_chars]
            for index in range(0, len(stripped), max_chars)
        ]
        for segment in segments:
            if current and current_chars + len(segment) + 1 > max_chars:
                flush()
            if start_line is None:
                start_line = number
                if source_type == "meeting_minutes":
                    chunk_heading = heading
            current.append(segment)
            current_chars += len(segment) + (1 if len(current) > 1 else 0)
            end_line = number
    flush()
    return chunks


def format_locator(source_type: str, locator: dict) -> str:
    if not isinstance(locator, dict):
        return ""
    parts = []
    if source_type == "meeting_transcript":
        if locator.get("timestamp"):
            parts.append(f"[{locator['timestamp']}]")
        if locator.get("line_start"):
            parts.append(f"lines {locator.get('line_start')}–{locator.get('line_end')}")
    elif source_type == "meeting_minutes":
        if locator.get("heading"):
            parts.append(locator["heading"])
        if locator.get("line_start"):
            parts.append(f"lines {locator.get('line_start')}–{locator.get('line_end')}")
    else:
        if locator.get("line_start"):
            parts.append(f"lines {locator.get('line_start')}–{locator.get('line_end')}")
        elif locator.get("part"):
            parts.append(f"part {locator['part']}")
    return " · ".join(parts)
