from collections.abc import Callable

from app.providers.llm.client import OpenAICompatibleLLM
from app.providers.llm.embeddings import OpenAICompatibleEmbeddings
from app.utils.text import split_text

PART_PROMPT = (
    "You are taking notes on one part of a longer meeting transcript. "
    "In bullet points, capture the topics discussed, decisions reached, action items with "
    "owners and dates, and any figures or names mentioned. Attribute points to speakers when "
    "the transcript labels them. Do not write an introduction or a conclusion, and do not "
    "invent anything: this is one section of several. Write the notes in Simplified Chinese."
)

MERGE_HEADER = (
    "Below are notes taken from consecutive parts of a single meeting, in order. "
    "Write the final Minutes of Meeting covering the whole meeting.\n\n"
)


def get_llm_client(config: dict) -> OpenAICompatibleLLM:
    return OpenAICompatibleLLM(
        base_url=(config.get("llm_base_url") or "").strip(),
        api_key=(config.get("llm_api_key") or "").strip(),
        model=(config.get("llm_model") or "").strip(),
        temperature=_number(config.get("llm_temperature"), 0.2),
        max_tokens=int(_number(config.get("llm_max_output_tokens"), 4000)),
        timeout=int(_number(config.get("llm_timeout_seconds"), 300)),
    )


def _enabled(value) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def embedding_enabled(config: dict) -> bool:
    return bool(
        _enabled(config.get("embedding_enabled"))
        and (config.get("embedding_model") or "").strip()
    )


def get_embedding_client(config: dict) -> OpenAICompatibleEmbeddings | None:
    """Return an optional embedding client; None means use FTS fallback."""
    if not _enabled(config.get("embedding_enabled")):
        return None
    model = (config.get("embedding_model") or "").strip()
    if not model:
        raise RuntimeError("Semantic search is enabled but no embedding model is configured.")
    base_url = (
        (config.get("embedding_base_url") or "").strip()
        or (config.get("llm_base_url") or "").strip()
    )
    if base_url.startswith("local://"):
        from app.providers.llm.embeddings import LocalFastEmbedEmbeddings
        return LocalFastEmbedEmbeddings(model=model)
    api_key = (
        (config.get("embedding_api_key") or "").strip()
        or (config.get("llm_api_key") or "").strip()
    )
    if not base_url:
        raise RuntimeError(
            "Semantic search is enabled but no embedding base URL is configured."
        )
    return OpenAICompatibleEmbeddings(
        base_url=base_url,
        api_key=api_key,
        model=model,
        timeout=int(_number(config.get("llm_timeout_seconds"), 120)),
    )


def generate_minutes(
    client: OpenAICompatibleLLM,
    transcript: str,
    prompt: str,
    chunk_chars: int,
    on_progress: Callable[[int, int], None] | None = None,
) -> str:
    """Summarise a transcript of any length.

    Transcripts that exceed the chunk size are summarised part by part and then
    merged, so meeting length is not capped by the model's context window.
    """
    chunks = split_text(transcript, chunk_chars)
    if len(chunks) == 1:
        return client.complete(prompt, f"Transcript:\n\n{transcript}")

    notes = []
    for index, chunk in enumerate(chunks, start=1):
        notes.append(f"### Part {index} of {len(chunks)}\n{client.complete(PART_PROMPT, chunk)}")
        if on_progress:
            on_progress(index, len(chunks))
    return client.complete(prompt, MERGE_HEADER + "\n\n".join(notes))


def _number(value, fallback: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return fallback
