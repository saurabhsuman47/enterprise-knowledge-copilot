"""Run against local PostgreSQL. Each test uses a rolled-back, isolated schema."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import psycopg
import pymupdf
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.dependencies import get_context_builder, get_llm_provider
from app.infrastructure.database.connection import Base, engine, get_db
from app.infrastructure.database.models import Document, DocumentChunk
from app.infrastructure.llm.llm_provider import LLMProvider
from app.infrastructure.repository.postgres_document_repository import (
    PostgresDocumentRepository,
)
from app.main import app
from app.services.generation.context_builder import ContextBuilder
from app.services.generation.prompts.rag_prompt import FALLBACK_ANSWER
from app.services.ingestion import service as ingestion
from app.services.retrieval import semantic_search as semantic
from app.services.retrieval import service as retrieval

VECTOR = [1.0] + [0.0] * 383
START = datetime(2025, 1, 1, tzinfo=UTC)
SWITCH = datetime(2026, 1, 1, tzinfo=UTC)


@pytest.fixture
def connection():
    schema = f"test_metadata_{uuid4().hex}"
    with engine.connect() as conn:
        conn.exec_driver_sql(f"CREATE SCHEMA {schema}")
        conn.exec_driver_sql(f"SET LOCAL search_path TO {schema}, public")
        conn.exec_driver_sql("CREATE EXTENSION IF NOT EXISTS vector")
        conn.exec_driver_sql("CREATE EXTENSION IF NOT EXISTS btree_gist")
        yield conn
        conn.rollback()


def test_m1_backfill(connection):
    connection.exec_driver_sql("""
        CREATE TABLE documents (
            id uuid PRIMARY KEY, filename varchar(255) NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now()
        );
        CREATE TABLE document_chunks (
            id serial PRIMARY KEY, doc_id uuid NOT NULL REFERENCES documents(id),
            chunk_index integer NOT NULL, content text NOT NULL, embedding vector(384) NOT NULL,
            UNIQUE (doc_id, chunk_index)
        );
        INSERT INTO documents VALUES (gen_random_uuid(), 'leave.md', '2025-01-01T00:00:00Z');
        INSERT INTO document_chunks (doc_id, chunk_index, content, embedding)
        SELECT id, 0, 'five days', array_fill(1.0, ARRAY[384])::vector FROM documents;
    """)
    revision_id = connection.exec_driver_sql("SELECT id FROM documents").scalar_one()
    migration = Path(__file__).parents[2] / "migrations/001_add_document_metadata.sql"
    # Keep the migration inside the test transaction.
    sql = migration.read_text().strip()
    assert sql.endswith("COMMIT;") and "BEGIN;" in sql
    connection.exec_driver_sql(sql.partition("BEGIN;")[2].removesuffix("COMMIT;"))

    with Session(connection) as db:
        (row,) = PostgresDocumentRepository(db).search(VECTOR, 1, as_of=START)
        assert row["document_id"] == row["logical_document_id"] == str(revision_id)
        assert row["version"] == 1
        assert row["effective_from"] == START
        assert row["effective_to"] is None
        assert row["content"] == "five days"
        assert row["page_number"] is row["token_count"] is None
        assert row["start_char"] is row["end_char"] is None


@pytest.fixture
def db(connection):
    Base.metadata.create_all(connection, checkfirst=False)
    with Session(connection, join_transaction_mode="create_savepoint") as session:
        yield session


@pytest.mark.parametrize("migrated", [False, True])
def test_full_text_search_storage(connection, migrated):
    if migrated:
        connection.exec_driver_sql(
            "CREATE TABLE document_chunks (id serial PRIMARY KEY, content text NOT NULL)"
        )
        connection.exec_driver_sql(
            "INSERT INTO document_chunks (content) VALUES ('Employees carry unused leave')"
        )
        sql = (
            Path(__file__).parents[2] / "migrations/002_add_full_text_search.sql"
        ).read_text()
        connection.exec_driver_sql(sql.partition("BEGIN;")[2].partition("COMMIT;")[0])
    else:
        Base.metadata.create_all(connection, checkfirst=False)
        connection.exec_driver_sql("""
            WITH doc AS (INSERT INTO documents (id, filename)
                VALUES (gen_random_uuid(), 'policy.md') RETURNING id)
            INSERT INTO document_chunks (doc_id, chunk_index, content, embedding)
            SELECT id, 0, 'Employees carry unused leave',
                   array_fill(1.0, ARRAY[384])::vector FROM doc
        """)

    def matches(query):
        return (
            connection.exec_driver_sql(
                "SELECT content FROM document_chunks WHERE search_vector "
                "@@ websearch_to_tsquery('pg_catalog.english', %s)",
                (query,),
            )
            .scalars()
            .all()
        )

    assert matches("employee leaves") == ["Employees carry unused leave"]
    assert not matches("expense")
    connection.exec_driver_sql(
        "UPDATE document_chunks SET content = 'Expense reimbursement'"
    )
    assert not matches("leave")
    assert matches("expenses") == ["Expense reimbursement"]
    index = connection.exec_driver_sql("""
        SELECT indexdef FROM pg_indexes
        WHERE schemaname = current_schema()
        AND indexname = 'document_chunks_search_vector_idx'
    """).scalar_one()
    assert "USING gin (search_vector)" in index
    column = connection.exec_driver_sql("""
        SELECT data_type, is_generated, generation_expression FROM information_schema.columns
        WHERE table_schema = current_schema() AND table_name = 'document_chunks'
        AND column_name = 'search_vector'
    """).one()
    assert column.data_type == "tsvector" and column.is_generated == "ALWAYS"
    assert "english" in column.generation_expression


def test_new_upload_defaults(db):
    repo = PostgresDocumentRepository(db)
    revision = repo.save_document(
        "leave.md",
        ["five days"],
        [VECTOR],
        token_counts=[2],
        source_offsets=[(0, 9)],
        page_numbers=[None],
    )
    (row,) = repo.search(VECTOR, 1)
    assert row["doc_id"] == row["document_id"] == str(revision.document_id)
    assert row["version"] == 1
    assert row["page_number"] is None
    assert row["token_count"] == 2


@pytest.mark.parametrize("filename", ["policy.txt", "policy.md"])
def test_source_offsets_round_trip(db, monkeypatch, filename):
    # Identical overlapping windows must point to different places in the source.
    source = "  " + "café\r\n" * 470
    monkeypatch.setattr(ingestion.get_settings(), "chunk_size", 250)
    monkeypatch.setattr(ingestion.get_settings(), "chunk_overlap", 30)
    monkeypatch.setattr(
        ingestion, "generate_embeddings", lambda texts: [VECTOR] * len(texts)
    )
    repo = PostgresDocumentRepository(db)
    ingestion.IngestionService(repo).ingest_document(filename, source.encode("utf-8"))
    rows = repo.search(VECTOR, 5)
    assert [row["start_char"] for row in rows] == [2, 2 + 220 * 6]
    assert rows[-1]["end_char"] == len(source) - 2
    for row in rows:
        assert row["page_number"] is None
        assert row["content"] == source[row["start_char"] : row["end_char"]]
        assert row["token_count"] == 250


def test_pdf_upload_keeps_page_local_offsets(db, monkeypatch):
    # 270 tokens per populated page give two windows starting at tokens 0 and 220.
    monkeypatch.setattr(ingestion.get_settings(), "chunk_size", 250)
    monkeypatch.setattr(ingestion.get_settings(), "chunk_overlap", 30)
    with pymupdf.open() as pdf:
        for word in ("leave", "", "holiday"):
            page = pdf.new_page()
            if word:
                line = " ".join([word] * 10)
                page.insert_text((72, 72), "\n".join([line] * 27))
        data = pdf.tobytes()

    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        pages = {page.number + 1: page.get_text("text") for page in pdf}

    monkeypatch.setitem(app.dependency_overrides, get_db, lambda: db)
    monkeypatch.setattr(
        ingestion, "generate_embeddings", lambda texts: [VECTOR] * len(texts)
    )
    monkeypatch.setattr(semantic, "generate_embedding", lambda query: VECTOR)
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/documents/upload",
            files={"file": ("policy.pdf", data, "application/pdf")},
        )
        assert response.status_code == 200
        assert response.json()["chunks_created"] == 4

        search = client.post("/api/v1/search", json={"query": "leave"})
        assert search.status_code == 200
        assert search.json()["query"] == "leave"
        rows = search.json()["results"]
    assert [(r["chunk_index"], r["page_number"], r["token_count"]) for r in rows] == [
        (0, 1, 250),
        (1, 1, 50),
        (2, 3, 250),
        (3, 3, 50),
    ]
    for row in rows:
        page_text = pages[row["page_number"]]
        start, end = row["start_char"], row["end_char"]
        assert 0 <= start < end <= len(page_text)
        assert page_text[start:end] == row["content"]

    for first, second in (rows[:2], rows[2:]):
        page_text = pages[first["page_number"]]
        assert first["start_char"] == 0
        assert second["end_char"] == len(page_text.rstrip())
        overlap = page_text[second["start_char"] : first["end_char"]]
        assert len(overlap.split()) == 30


def test_upload_search_and_chat_cite_the_uploaded_pdf(db, monkeypatch):
    class DeterministicProvider(LLMProvider):
        def __init__(self):
            self.prompts = []
            self.answer = "Employees can carry five unused leave days [S1]."

        def generate(self, system_prompt: str, user_prompt: str) -> str:
            self.prompts.append((system_prompt, user_prompt))
            return self.answer

    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.new_page().insert_text(
            (72, 72), "Employees can carry five unused leave days into January."
        )
        data = pdf.tobytes()

    provider = DeterministicProvider()
    monkeypatch.setitem(app.dependency_overrides, get_db, lambda: db)
    monkeypatch.setitem(app.dependency_overrides, get_llm_provider, lambda: provider)
    monkeypatch.setitem(
        app.dependency_overrides,
        get_context_builder,
        lambda: ContextBuilder(lambda text: len(text.split()), 4096, 256, 16),
    )
    monkeypatch.setattr(
        ingestion, "generate_embeddings", lambda texts: [VECTOR] * len(texts)
    )
    monkeypatch.setattr(semantic, "generate_embedding", lambda query: VECTOR)

    with TestClient(app) as client:
        upload = client.post(
            "/api/v1/documents/upload",
            files={"file": ("leave-policy.pdf", data, "application/pdf")},
        )
        assert upload.status_code == 200
        document_id = upload.json()["document_id"]

        search = client.post(
            "/api/v1/search",
            json={
                "query": "How much holiday rolls over?",
                "mode": "hybrid",
                "top_k": 3,
            },
        )
        assert search.status_code == 200
        passage = search.json()["results"][0]
        assert passage["document_id"] == document_id
        assert passage["page_number"] == 2

        chat = client.post(
            "/api/v1/chat",
            json={"question": "How much holiday rolls over?", "top_k": 3},
        )
        assert chat.status_code == 200, chat.text
        assert chat.json()["answer"] == provider.answer
        assert chat.json()["retrieval_strategy"] == "hybrid"
        assert chat.json()["sources"] == [
            {
                "source_id": "S1",
                **{
                    key: passage[key]
                    for key in (
                        "chunk_id",
                        "document_id",
                        "logical_document_id",
                        "version",
                        "filename",
                        "page_number",
                        "start_char",
                        "end_char",
                        "chunk_index",
                        "content",
                    )
                },
            }
        ]
        assert passage["content"] in provider.prompts[0][1]

        provider.answer = "Employees can carry ten days [S9]."
        bad = client.post(
            "/api/v1/chat", json={"question": "How much holiday rolls over?"}
        )
        assert bad.status_code == 502
        assert bad.json()["detail"] == "LLM response could not be used"

        calls_before = len(provider.prompts)
        before_upload = (
            datetime.fromisoformat(passage["effective_from"]) - timedelta(seconds=1)
        ).isoformat()
        absent = client.post(
            "/api/v1/chat",
            json={"question": "How much holiday rolls over?", "as_of": before_upload},
        )
        assert absent.status_code == 200
        assert absent.json()["answer"] == FALLBACK_ANSWER
        assert absent.json()["sources"] == []
        assert len(provider.prompts) == calls_before


@pytest.mark.parametrize("start, end", [(None, 9), (0, None), (-1, 8), (0, 8)])
def test_reject_invalid_offsets(db, start, end):
    doc = Document(filename="leave.md")
    db.add(doc)
    db.flush()
    db.add(
        DocumentChunk(
            doc_id=doc.id,
            chunk_index=0,
            content="five days",
            embedding=VECTOR,
            start_char=start,
            end_char=end,
        )
    )
    with pytest.raises(IntegrityError) as error:
        db.flush()
    assert isinstance(error.value.orig, psycopg.Error)
    assert error.value.orig.diag.constraint_name == "document_chunks_valid_offsets"


def test_search_switches_revisions_at_exact_boundary(db):
    policy = uuid4()
    for version, start, end, content in (
        (1, START, SWITCH, "five days"),
        (2, SWITCH, None, "ten days"),
    ):
        doc = Document(
            filename="leave.pdf",
            logical_document_id=policy,
            version=version,
            effective_from=start,
            effective_to=end,
        )
        db.add(doc)
        db.flush()
        db.add(
            DocumentChunk(
                doc_id=doc.id,
                chunk_index=0,
                content=content,
                embedding=VECTOR,
                page_number=3,
                token_count=2,
            )
        )
    db.flush()
    repo = PostgresDocumentRepository(db)
    assert not repo.search(VECTOR, 5, as_of=START - timedelta(seconds=1))
    (old,) = repo.search(VECTOR, 5, as_of=SWITCH - timedelta(microseconds=1))
    (new,) = repo.search(VECTOR, 5, as_of=SWITCH)
    assert old["content"] == "five days" and new["content"] == "ten days"
    assert old["document_id"] != new["document_id"]
    assert new["logical_document_id"] == str(policy)
    assert new["filename"] == "leave.pdf"
    assert new["page_number"] == 3 and new["token_count"] == 2


@pytest.mark.parametrize(
    "version, start, end, constraint",
    [
        (1, SWITCH, None, "documents_logical_version"),
        (2, START, None, "documents_no_overlap"),
        (2, SWITCH, SWITCH, "documents_valid_period"),
    ],
)
def test_invalid_revision(db, version, start, end, constraint):
    policy = uuid4()
    db.add(
        Document(
            filename="old",
            logical_document_id=policy,
            effective_from=START,
            effective_to=SWITCH,
        )
    )
    db.flush()
    db.add(
        Document(
            filename="new",
            logical_document_id=policy,
            version=version,
            effective_from=start,
            effective_to=end,
        )
    )
    with pytest.raises(IntegrityError) as error:
        db.flush()
    assert isinstance(error.value.orig, psycopg.Error)
    assert error.value.orig.diag.constraint_name == constraint


def test_revision_id_is_immutable(db):
    doc = Document(filename="leave.md")
    db.add(doc)
    db.flush()
    doc.id = uuid4()
    with pytest.raises(IntegrityError, match="revision ID is immutable"):
        db.flush()


@pytest.mark.parametrize("replace", [False, True])
def test_failed_batch_rolls_back_entire_revision(db, replace):
    repo = PostgresDocumentRepository(db)
    original = "five days"
    logical_id = None
    switch = None
    if replace:
        saved = repo.save_document(
            "old.pdf",
            [original],
            [VECTOR],
            token_counts=[2],
            source_offsets=[(0, 9)],
            page_numbers=[3],
        )
        logical_id = saved.logical_document_id
        switch = saved.effective_from + timedelta(days=1)

    # The second chunk violates the database's source-length constraint.
    with pytest.raises(IntegrityError):
        repo.save_document(
            "new.pdf",
            [original, "bad"],
            [VECTOR, VECTOR],
            token_counts=[2, 1],
            source_offsets=[(0, 9), (0, 1)],
            page_numbers=[3, 4],
            logical_document_id=logical_id,
            effective_from=switch,
        )

    documents = db.scalars(select(Document)).all()
    chunks = db.scalars(select(DocumentChunk)).all()
    assert len(documents) == len(chunks) == int(replace)
    if replace:
        assert documents[0].id == saved.document_id
        assert documents[0].effective_to is None
        assert repo.search(VECTOR, 1, as_of=switch)[0]["content"] == "five days"


def test_scheduled_uploads_and_stored_vectors(db, monkeypatch):
    import numpy as np

    monkeypatch.setitem(app.dependency_overrides, get_db, lambda: db)
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((72, 72), "Annual leave")
        pdf.new_page()
        pdf.new_page().insert_text((72, 72), "Five days")
        data = pdf.tobytes()

    with TestClient(app) as client:

        def upload(name, content, **fields):
            return client.post(
                "/api/v1/documents/upload", files={"file": (name, content)}, data=fields
            )

        original = upload("old.pdf", data)
        assert original.status_code == 200
        logical_id = original.json()["logical_document_id"]
        switch = datetime.now(UTC) + timedelta(days=2)
        fields = {
            "logical_document_id": logical_id,
            "effective_from": switch.isoformat(),
        }
        second = upload("policy.txt", b"Ten days", **fields)
        assert second.status_code == 200
        assert second.json()["version"] == 2
        assert second.json()["logical_document_id"] == logical_id

        for invalid in [
            {"logical_document_id": logical_id},
            {"effective_from": switch.isoformat()},
            fields,
            dict(fields, effective_from=(switch - timedelta(days=1)).isoformat()),
            dict(fields, logical_document_id=str(uuid4())),
        ]:
            assert upload("bad.md", b"Invalid", **invalid).status_code == 400

        third_start = switch + timedelta(days=1)
        third = upload(
            "policy.md",
            b"# Holiday",
            logical_document_id=logical_id,
            effective_from=third_start.isoformat(),
        )
        assert third.status_code == 200
        assert third.json()["version"] == 3

        def search(**params):
            result = client.post("/api/v1/search", json={"query": "leave", **params})
            assert result.status_code == 200
            return result.json()["results"]

        assert {(r["version"], r["page_number"]) for r in search()} == {(1, 1), (1, 3)}
        assert [r["version"] for r in search(as_of=switch.isoformat())] == [2]
        assert [r["version"] for r in search(as_of=third_start.isoformat())] == [3]

    rows = db.scalars(
        select(DocumentChunk)
        .join(Document)
        .order_by(Document.version, DocumentChunk.chunk_index)
    ).all()
    assert [(r.content, r.page_number, r.token_count) for r in rows] == [
        ("Annual leave", 1, 2),
        ("Five days", 3, 2),
        ("Ten days", None, 2),
        ("# Holiday", None, 2),
    ]
    for row in rows:
        np.testing.assert_allclose(
            row.embedding, semantic.generate_embedding(row.content), atol=1e-5
        )


@pytest.fixture
def keyword_repository(db):
    repo = PostgresDocumentRepository(db)
    chunks = [
        "annual leave",
        "annual leave",
        "annual handbook rules about leave",
        "Expense reimbursement",
    ]
    repo.save_document(
        "handbook.pdf",
        chunks,
        [VECTOR] * len(chunks),
        token_counts=[2, 2, 5, 2],
        source_offsets=[(0, len(chunk)) for chunk in chunks],
        page_numbers=[1, 1, 3, 4],
    )
    return repo


def test_keyword_ranking_and_shared_source_metadata(keyword_repository):
    from app.services.retrieval.keyword_search import KeywordSearch

    repo = keyword_repository
    ranked = KeywordSearch(repo).search("annual leave")
    assert [r["chunk_index"] for r in ranked] == [0, 1, 2]
    assert ranked[0]["score"] == ranked[1]["score"] > ranked[2]["score"]
    assert ranked[0]["chunk_id"] < ranked[1]["chunk_id"]
    assert repo.keyword_search("annual leave", 2) == ranked[:2]
    vector_rows = {row["chunk_id"]: row for row in repo.search(VECTOR, 20)}
    for row in ranked:
        metadata = {key: value for key, value in row.items() if key != "score"}
        vector_metadata = {
            key: value
            for key, value in vector_rows[row["chunk_id"]].items()
            if key != "distance"
        }
        assert metadata == vector_metadata


@pytest.mark.parametrize(
    "query, indexes",
    [
        ('"annual leave"', [0, 1]),
        ("leaves", [0, 1, 2]),
        ("annual -handbook", [0, 1]),
        ("leave OR reimbursement", [0, 1, 2, 3]),
        ("annual reimbursement", []),
        ("nonexistent", []),
        ("the and", []),
        ('""" ) &', []),
        ("'; DROP TABLE documents; --", []),
    ],
)
def test_keyword_query_parsing(keyword_repository, query, indexes):
    rows = keyword_repository.keyword_search(query, 20)
    assert sorted(row["chunk_index"] for row in rows) == indexes


@pytest.mark.parametrize("mode", ["semantic", "keyword", "hybrid"])
def test_retrieval_revision_filtering_before_limit(db, monkeypatch, mode):
    repo = PostgresDocumentRepository(db)
    monkeypatch.setattr(semantic, "generate_embedding", lambda _: VECTOR)
    service = retrieval.RetrievalService(repo)

    def search(query, top_k, **kwargs):
        return service.retrieve(query, top_k, mode=mode, **kwargs)

    original = repo.save_document(
        "old.md",
        ["annual leave"],
        [VECTOR],
        token_counts=[2],
        source_offsets=[(0, 12)],
        page_numbers=[None],
    )
    switch = original.effective_from + timedelta(days=1)
    replacement = repo.save_document(
        "new.md",
        ["annual leave annual leave"],
        [VECTOR],
        token_counts=[4],
        source_offsets=[(0, 25)],
        page_numbers=[None],
        logical_document_id=original.logical_document_id,
        effective_from=switch,
    )
    assert search("leave", 1)[0]["document_id"] == str(original.document_id)
    assert not search("leave", 1, as_of=original.effective_from - timedelta(seconds=1))
    assert (
        search("leave", 1, as_of=switch - timedelta(microseconds=1))[0]["version"] == 1
    )
    row = search("leave", 1, as_of=switch)[0]
    assert row["document_id"] == str(replacement.document_id) and row["version"] == 2
