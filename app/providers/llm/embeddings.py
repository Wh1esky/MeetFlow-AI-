"""Optional OpenAI-compatible embeddings client."""
import threading

from openai import OpenAI

_USAGE_LOCK = threading.Lock()
_USAGE = {
    "requests": 0, "input_tokens": 0, "output_tokens": 0,
    "total_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0,
}


def reset_usage() -> None:
    with _USAGE_LOCK:
        for key in _USAGE:
            _USAGE[key] = 0


def get_usage() -> dict:
    with _USAGE_LOCK:
        return dict(_USAGE)


def _record_usage(usage) -> None:
    if usage is None:
        return
    tokens = int(getattr(usage, "total_tokens", 0) or 0)
    with _USAGE_LOCK:
        _USAGE["requests"] += 1
        _USAGE["input_tokens"] += tokens
        _USAGE["total_tokens"] += tokens


def _record_request() -> None:
    with _USAGE_LOCK:
        _USAGE["requests"] += 1


class OpenAICompatibleEmbeddings:
    """Call an OpenAI-compatible /embeddings endpoint in bounded batches."""

    def __init__(self, base_url: str, api_key: str, model: str, timeout: int = 120):
        if not base_url:
            raise RuntimeError("No embedding base URL configured.")
        if not model:
            raise RuntimeError("No embedding model configured.")
        self.model = model
        self.timeout = timeout
        self._client = OpenAI(
            base_url=base_url, api_key=api_key or "not-needed",
            timeout=timeout, max_retries=2,
        )

    def embed(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = [text if text else " " for text in texts[start:start + batch_size]]
            response = self._client.embeddings.create(model=self.model, input=batch)
            _record_usage(getattr(response, "usage", None))
            items = sorted(response.data, key=lambda item: item.index)
            if len(items) != len(batch):
                raise RuntimeError(
                    f"Embedding provider returned {len(items)} vectors for {len(batch)} inputs."
                )
            vectors.extend([float(value) for value in item.embedding] for item in items)
        return vectors

    def check(self) -> str:
        vector = self.embed(["ping"])[0]
        return f"Embedding model {self.model} returned {len(vector)} dimensions."


class LocalFastEmbedEmbeddings:
    """In-process ONNX embeddings for low-cost/local deployments."""

    def __init__(self, model: str):
        if not model:
            raise RuntimeError("No embedding model configured.")
        self.model = model
        self._embedder = None

    def _load(self):
        if self._embedder is None:
            try:
                from fastembed import TextEmbedding
            except ImportError as exc:
                raise RuntimeError(
                    "Local embeddings require the optional fastembed package."
                ) from exc
            self._embedder = TextEmbedding(model_name=self.model)
        return self._embedder

    def embed(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        inputs = [text if text else " " for text in texts]
        vectors = self._load().embed(inputs, batch_size=batch_size)
        _record_request()
        return [
            [float(value) for value in (vector.tolist() if hasattr(vector, "tolist") else vector)]
            for vector in vectors
        ]

    def check(self) -> str:
        vector = self.embed(["ping"])[0]
        return f"Local embedding model {self.model} returned {len(vector)} dimensions."
