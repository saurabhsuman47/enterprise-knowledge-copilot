import uuid
from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    DDL,
    CheckConstraint,
    Computed,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    event,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import TSVECTOR, UUID, ExcludeConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.infrastructure.database.connection import Base


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    filename: Mapped[str] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )
    logical_document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), server_default=func.gen_random_uuid()
    )
    version: Mapped[int] = mapped_column(server_default=text("1"))
    effective_from: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    effective_to: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    __table_args__ = (
        CheckConstraint("version >= 1", name="documents_positive_version"),
        CheckConstraint("effective_to > effective_from", name="documents_valid_period"),
        UniqueConstraint(
            "logical_document_id", "version", name="documents_logical_version"
        ),
        ExcludeConstraint(
            (logical_document_id, "="),
            (func.tstzrange(effective_from, effective_to, "[)"), "&&"),
            name="documents_no_overlap",
            using="gist",
        ),
    )


# Apply the same revision ID protection on fresh databases as on M1 upgrades.
event.listen(
    Document.__table__,
    "after_create",
    DDL("""
        CREATE OR REPLACE FUNCTION prevent_document_id_change() RETURNS trigger
        LANGUAGE plpgsql AS $$
        BEGIN
            RAISE EXCEPTION 'Document revision ID is immutable' USING ERRCODE = '23514';
        END;
        $$
    """),
)
event.listen(
    Document.__table__,
    "after_create",
    DDL("""
        CREATE TRIGGER documents_immutable_id
        BEFORE UPDATE OF id ON documents
        FOR EACH ROW WHEN (OLD.id IS DISTINCT FROM NEW.id)
        EXECUTE FUNCTION prevent_document_id_change()
    """),
)


class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    id: Mapped[int] = mapped_column(primary_key=True)

    doc_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )

    chunk_index: Mapped[int] = mapped_column(Integer)
    content: Mapped[str] = mapped_column(Text)
    search_vector: Mapped[str] = mapped_column(
        TSVECTOR,
        Computed(
            "to_tsvector('pg_catalog.english'::regconfig, content)",
            persisted=True,
        ),
    )
    page_number: Mapped[int | None] = mapped_column(Integer)
    token_count: Mapped[int | None] = mapped_column(Integer)
    start_char: Mapped[int | None] = mapped_column(Integer)
    end_char: Mapped[int | None] = mapped_column(Integer)

    embedding: Mapped[list[float]] = mapped_column(Vector(384))

    __table_args__ = (
        Index(
            "document_chunks_search_vector_idx", "search_vector", postgresql_using="gin"
        ),
        UniqueConstraint("doc_id", "chunk_index"),
        CheckConstraint(
            "(start_char IS NULL AND end_char IS NULL) OR "
            "(start_char IS NOT NULL AND end_char IS NOT NULL AND start_char >= 0 "
            "AND end_char = start_char + char_length(content))",
            name="document_chunks_valid_offsets",
        ),
    )
