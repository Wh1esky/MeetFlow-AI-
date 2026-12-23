"""End-to-end RGB RAG sample evaluation through the PydanticAI Assistant."""
from __future__ import annotations

import argparse
import json
import uuid
from datetime import date
from pathlib import Path

from eval.common import (
    PUBLIC_DATA, bootstrap_eval_app, extract_json_object, load_jsonl,
    relative_data, sha256_file, utc_stamp, write_result,
)

DATA_FILE = PUBLIC_DATA / "rgb" / "zh_refine.json"


def _index_example(app, user_id: int, example: dict) -> tuple[int, set[int], int]:
    from app import settings
    from app.action_center import Project
    from app.assistant.embeddings import embed_chunks
    from app.assistant.indexing import ensure_fts_schema
    from app.assistant.models import KnowledgeChunk, ProjectFile
    from app.assistant.retrieval import index_chunk_fts
    from app.assistant.text_extract import chunk_source, source_digest
    from app.extensions import db
    from app.models import utcnow

    with app.app_context():
        project = Project(
            user_id=user_id, name=f"Eval RGB: {example.get('id')}",
            start_date=date.today(), working_days="1,2,3,4,5",
        )
        db.session.add(project)
        db.session.commit()
        files = []
        positive_ids = set()
        for label, prefix, passages in (
            ("positive", "positive", example.get("positive") or []),
            ("negative", "negative", example.get("negative") or []),
        ):
            for index, text in enumerate(passages, start=1):
                text = str(text or "")
                project_file = ProjectFile(
                    project_id=project.id,
                    uploaded_by_id=user_id,
                    filename=f"{prefix}_{index}.txt",
                    stored_filename=f"eval-{uuid.uuid4().hex}.txt",
                    mime_type="text/plain",
                    file_size=len(text.encode("utf-8")),
                    sha256=source_digest(text),
                    status="ready",
                    indexed_at=utcnow(),
                )
                db.session.add(project_file)
                db.session.flush()
                if label == "positive":
                    positive_ids.add(project_file.id)
                files.append((project_file, text))
        chunks = []
        for project_file, text in files:
            for index, (chunk_text, locator) in enumerate(chunk_source("file", text)):
                chunks.append(KnowledgeChunk(
                    project_id=project.id,
                    source_type="file",
                    source_id=project_file.id,
                    file_id=project_file.id,
                    chunk_index=index,
                    text=chunk_text,
                    locator_json=json.dumps(locator, ensure_ascii=False),
                    text_hash=source_digest(chunk_text),
                    source_hash=project_file.sha256,
                ))
        embed_chunks(chunks, settings.snapshot())
        db.session.add_all(chunks)
        db.session.flush()
        ensure_fts_schema()
        for chunk in chunks:
            index_chunk_fts(chunk)
        db.session.commit()
        return project.id, positive_ids, len(files)


def _judge(client, question: str, gold_answers: list[str], candidate: str) -> tuple[bool, str]:
    system = (
        "You are a strict grader for a question-answering benchmark. Decide whether the candidate "
        "answer conveys the essential fact required by the reference answer(s). Wording differences "
        "and extra detail are allowed, but a missing required fact is incorrect. Ignore citation "
        "markers and formatting. Return ONLY JSON: {\"correct\": true_or_false, \"reason\": \"...\"}."
    )
    user = (
        f"Question: {question}\n"
        f"Reference answers: {json.dumps(gold_answers, ensure_ascii=False)}\n"
        f"Candidate answer: {candidate}\n"
        "Return the JSON verdict now."
    )
    try:
        raw = client.complete(system, user)
        parsed = extract_json_object(raw)
        if parsed:
            correct = parsed.get("correct")
            if isinstance(correct, str) and correct.strip().lower() in {"true", "false"}:
                correct = correct.strip().lower() == "true"
            if isinstance(correct, bool):
                return correct, str(parsed.get("reason") or "")
    except Exception as exc:
        return False, f"judge error: {exc}"
    return False, "judge returned an unparsable verdict"


def run_rgb_eval(env, limit: int = 10) -> dict:
    app = env.app
    examples = load_jsonl(DATA_FILE)[:limit]
    with app.app_context():
        from app import settings
        from app.action_center import Project
        from app.assistant.agent.runtime import run_assistant_agent
        from app.assistant.models import AssistantConversation
        from app.assistant.retrieval import search_chunks
        from app.extensions import db
        from app.providers.llm import get_llm_client

        client = get_llm_client(settings.snapshot())
        records = []
        for example in examples:
            question = str(example.get("query") or "")
            gold = [str(item) for item in (example.get("answer") or [])]
            record = {
                "id": example.get("id"),
                "question": question,
                "gold_answers": gold,
                "positive_passages": len(example.get("positive") or []),
                "negative_passages": len(example.get("negative") or []),
            }
            try:
                project_id, positive_ids, indexed_sources = _index_example(
                    app, env.user_id, example,
                )
                project = db.session.get(Project, project_id)
                retrieved = search_chunks(project_id, question, limit=5)
                retrieval_hit = any(
                    chunk.file_id in positive_ids for chunk in retrieved
                )
                conversation = AssistantConversation(
                    user_id=env.user_id,
                    project_id=project.id,
                    title=f"Eval RGB {example.get('id')}",
                )
                db.session.add(conversation)
                db.session.commit()
                result = run_assistant_agent(
                    project_id=project.id,
                    meeting_id=None,
                    conversation_id=conversation.id,
                    user_id=env.user_id,
                    question=question,
                    request_id=f"eval-rgb-{example.get('id')}",
                )
                candidate = result["answer"]
                correct, reason = _judge(client, question, gold, candidate)
                record.update({
                    "indexed_sources": indexed_sources,
                    "retrieval_positive_hit@5": retrieval_hit,
                    "candidate_answer": candidate,
                    "citations": result.get("citations", []),
                    "cited_source_titles": [
                        source.get("title") for source in result.get("sources", [])
                    ],
                    "citation_present": bool(result.get("citations")),
                    "judge_correct": correct,
                    "judge_reason": reason,
                })
            except Exception as exc:
                record.update({
                    "error": f"{type(exc).__name__}: {exc}",
                    "retrieval_positive_hit@5": False,
                    "citation_present": False,
                    "judge_correct": False,
                })
            records.append(record)
        answered = [record for record in records if not record.get("error")]
        correct = sum(1 for record in records if record.get("judge_correct"))
        citation_present = sum(1 for record in answered if record.get("citation_present"))
        retrieval_hit = sum(1 for record in records if record.get("retrieval_positive_hit@5"))
        return {
            "benchmark": "RGB (zh_refine) sample",
            "split": "refine",
            "metric_definition": {
                "answer_accuracy": "LLM-judge correctness against RGB reference answers",
                "citation_rate": "share of successful answers with at least one citation",
                "retrieval_positive_hit@5": "share of queries whose raw-question FTS5 top-5 includes a chunk from an RGB positive passage",
                "sample_note": "first N examples; not the full benchmark",
            },
            "data": {
                "file": relative_data(DATA_FILE),
                "sha256": sha256_file(DATA_FILE),
            },
            "examples_evaluated": len(records),
            "answer_accuracy": round(correct / len(records), 5) if records else 0.0,
            "citation_rate": round(citation_present / len(answered), 5) if answered else 0.0,
            "retrieval_positive_hit@5": round(retrieval_hit / len(records), 5) if records else 0.0,
            "errors": sum(1 for record in records if record.get("error")),
            "environment": env.metadata,
            "run_at": utc_stamp(),
            "records": records,
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()
    env = bootstrap_eval_app()
    try:
        with env.app.app_context():
            result = run_rgb_eval(env, limit=args.limit)
        write_result("rag_rgb.json", result)
        print(json.dumps({
            "answer_accuracy": result["answer_accuracy"],
            "citation_rate": result["citation_rate"],
            "retrieval_positive_hit@5": result["retrieval_positive_hit@5"],
            "errors": result["errors"],
            "examples_evaluated": result["examples_evaluated"],
        }, ensure_ascii=False))
    finally:
        env.cleanup()


if __name__ == "__main__":
    main()
