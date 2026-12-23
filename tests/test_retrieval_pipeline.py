from datetime import date

from sqlalchemy import text

from app import settings
from app.action_center import Project
from app.assistant.indexing import create_project_file, index_project_file
from app.assistant.models import KnowledgeChunk
from app.assistant.retrieval import search_chunks_with_meta
from app.assistant.retrieval import _fuse
from app.assistant.sparse import sparse_enabled
from app.providers.llm import get_embedding_client
from app.providers.llm.embeddings import LocalFastEmbedEmbeddings
from app.extensions import db


def test_query_tokens_drop_english_question_stopwords_but_keep_entities():
    from app.assistant.retrieval import _query_tokens

    tokens = _query_tokens("What is the actual spending mentioned in the Budget Review transcript?")

    assert "what" not in tokens
    assert "is" not in tokens
    assert "the" not in tokens
    assert "in" not in tokens
    assert {"actual", "spending", "budget", "review", "transcript"}.issubset(tokens)


from types import SimpleNamespace


def test_fts_index_keeps_repeated_term_frequency(app, admin):
    with app.app_context():
        project = Project(
            user_id=admin.id, name="Retrieval pipeline",
            start_date=date(2026, 1, 5), working_days="1,2,3,4,5",
        )
        db.session.add(project)
        db.session.commit()
        file_row = create_project_file(
            project, "facts.md",
            b"alpha alpha alpha beta\n\nThe launch date is 2026-06-15.",
            admin.id,
        )
        index_project_file(file_row)
        chunk = KnowledgeChunk.query.filter_by(project_id=project.id).first()
        assert chunk is not None
        tokens = db.session.execute(
            text("SELECT tokens FROM knowledge_chunk_fts WHERE chunk_id = :chunk_id"),
            {"chunk_id": chunk.id},
        ).scalar_one()
        assert tokens.split().count("alpha") == 3


def test_retrieval_pipeline_uses_configured_candidate_and_source_limit(app, admin):
    with app.app_context():
        assert settings.get_int("retrieval_candidate_k") == 50
        assert settings.get_int("retrieval_rerank_k") == 10
        assert settings.get_int("retrieval_per_source_limit") == 3
        project = Project(
            user_id=admin.id, name="Retrieval pipeline settings",
            start_date=date(2026, 1, 5), working_days="1,2,3,4,5",
        )
        db.session.add(project)
        db.session.commit()
        for index in range(5):
            file_row = create_project_file(
                project, f"note_{index}.md",
                f"alpha topic source {index} alpha detail".encode("utf-8"),
                admin.id,
            )
            index_project_file(file_row)
        meta = search_chunks_with_meta(project.id, "alpha topic", limit=10)
        assert meta["candidate_k"] == 50
        assert meta["rerank_k"] == 10
        assert meta["per_source_limit"] == 3
        assert meta["reranker"] in {"none", "lexical", "cross_encoder"}
        assert meta["chunks"]


def test_local_embedding_client_is_selected_without_api_key():
    client = get_embedding_client({
        "embedding_enabled": "true",
        "embedding_model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "embedding_base_url": "local://fastembed",
        "llm_base_url": "https://api.deepseek.com",
        "llm_api_key": "secret",
    })
    assert isinstance(client, LocalFastEmbedEmbeddings)
    assert client.model == "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def test_rrf_weights_change_route_order():
    keyword = SimpleNamespace(id=1)
    dense = SimpleNamespace(id=2)
    keyword_first = _fuse(
        [keyword], [dense], 2, keyword_weight=1.0, dense_weight=0.0,
    )
    dense_first = _fuse(
        [keyword], [dense], 2, keyword_weight=0.0, dense_weight=1.0,
    )
    assert keyword_first[0].id == 1
    assert dense_first[0].id == 2


def test_sparse_route_requires_flag_and_http_endpoint():
    base = {
        "embedding_enabled": "true",
        "retrieval_sparse_enabled": "true",
        "embedding_base_url": "http://127.0.0.1:8020/v1",
        "embedding_model": "BAAI/bge-m3",
    }
    assert sparse_enabled(base)
    assert not sparse_enabled({**base, "retrieval_sparse_enabled": "false"})
    assert not sparse_enabled({**base, "embedding_base_url": "local://fastembed"})
