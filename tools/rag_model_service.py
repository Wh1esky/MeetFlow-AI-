"""Serve BGE-M3 embeddings and BGE reranking from the prior ScholarRAG models.

Run this with the Python environment that has FlagEmbedding/torch/sentence-
transformers installed (for this workspace: the conda ``comp5511`` environment):

    python tools/rag_model_service.py --port 8020

The service exposes the small OpenAI-compatible subset used by this project:
POST /v1/embeddings and POST /rerank.
"""
from __future__ import annotations

import argparse
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def _default_model_root() -> Path:
    return Path(os.environ.get(
        "RAG_BASE_DIR", r"D:\桌面\polyu\sem2\5201\RAG_base",
    ))


def _response(handler, status: int, payload: dict) -> None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8020)
    parser.add_argument("--embedding-model", default="")
    parser.add_argument("--reranker-model", default="")
    parser.add_argument("--tokenizer", default="")
    args = parser.parse_args()
    root = _default_model_root()
    embedding_path = Path(args.embedding_model or root / "models" / "embedding" / "bge-m3")
    reranker_path = Path(args.reranker_model or root / "models" / "reranker" / "bge-reranker-base")

    import torch
    # FlagEmbedding 1.3.x still imports this removed transformers helper.
    import transformers.utils.import_utils as _tiu
    if not hasattr(_tiu, "is_torch_fx_available"):
        _tiu.is_torch_fx_available = lambda: True
    from FlagEmbedding import BGEM3FlagModel
    from sentence_transformers import CrossEncoder
    from transformers import AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"loading BGE-M3 embeddings from {embedding_path} on {device}", flush=True)
    embedder = BGEM3FlagModel(str(embedding_path), use_fp16=(device == "cuda"))
    print(f"loading reranker from {reranker_path} on {device}", flush=True)
    reranker = CrossEncoder(str(reranker_path), max_length=512, device=device)
    # The local RAG_base reranker copy lacks tokenizer files; BGE-M3 ships the
    # same XLM-R tokenizer. Without it CrossEncoder silently tokenizes to <unk>.
    tokenizer_path = Path(args.tokenizer) if args.tokenizer else embedding_path
    reranker.tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path))
    lock = threading.Lock()
    print(f"ready on http://{args.host}:{args.port}", flush=True)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *values):  # noqa: A002
            print("request:", format % values, flush=True)

        def do_GET(self):
            if self.path.rstrip("/") == "/health":
                _response(self, 200, {
                    "ok": True, "device": device,
                    "embedding_model": str(embedding_path),
                    "reranker_model": str(reranker_path),
                })
                return
            _response(self, 404, {"error": "not found"})

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                path = self.path.rstrip("/")
                if path == "/v1/embeddings":
                    texts = body.get("input", "")
                    if isinstance(texts, str):
                        texts = [texts]
                    if not isinstance(texts, list):
                        raise ValueError("input must be a string or a list of strings")
                    with lock:
                        vectors = embedder.encode(
                            [str(text or " ") for text in texts],
                            batch_size=16,
                            return_dense=True,
                            return_sparse=False,
                            return_colbert_vecs=False,
                        )["dense_vecs"]
                    data = [
                        {
                            "object": "embedding",
                            "index": index,
                            "embedding": [float(value) for value in vector],
                        }
                        for index, vector in enumerate(vectors)
                    ]
                    _response(self, 200, {
                        "object": "list",
                        "model": body.get("model", "BAAI/bge-m3"),
                        "data": data,
                        "usage": {"prompt_tokens": 0, "total_tokens": 0},
                    })
                    return
                if path == "/rerank":
                    query = str(body.get("query") or "")
                    documents = body.get("documents", body.get("texts", []))
                    if not isinstance(documents, list):
                        raise ValueError("documents must be a list")
                    with lock:
                        scores = reranker.predict(
                            [[query, str(document or "")] for document in documents]
                        )
                    order = sorted(
                        range(len(documents)),
                        key=lambda index: float(scores[index]),
                        reverse=True,
                    )
                    top_n = int(body.get("top_n") or len(order))
                    _response(self, 200, {
                        "model": body.get("model", "BAAI/bge-reranker-base"),
                        "results": [
                            {
                                "index": index,
                                "relevance_score": float(scores[index]),
                            }
                            for index in order[:top_n]
                        ],
                        "usage": {"total_tokens": 0},
                    })
                    return
                if path in {"/v1/sparse", "/sparse"}:
                    texts = body.get("input", "")
                    if isinstance(texts, str):
                        texts = [texts]
                    if not isinstance(texts, list):
                        raise ValueError("input must be a string or a list of strings")
                    with lock:
                        weights = embedder.encode(
                            [str(text or " ") for text in texts],
                            batch_size=16,
                            return_dense=False,
                            return_sparse=True,
                            return_colbert_vecs=False,
                        )["lexical_weights"]
                    _response(self, 200, {
                        "object": "list",
                        "model": body.get("model", "BAAI/bge-m3"),
                        "data": [
                            {
                                "object": "sparse",
                                "index": index,
                                "weights": {
                                    str(token): float(value)
                                    for token, value in dict(vector).items()
                                },
                            }
                            for index, vector in enumerate(weights)
                        ],
                        "usage": {"prompt_tokens": 0, "total_tokens": 0},
                    })
                    return
                _response(self, 404, {"error": "not found"})
            except Exception as exc:
                print("request failed:", repr(exc), flush=True)
                _response(self, 500, {"error": str(exc)})

    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
