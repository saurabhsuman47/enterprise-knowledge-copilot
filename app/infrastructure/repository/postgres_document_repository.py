from datetime import datetime
from uuid import UUID

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.entities import SavedRevision
from app.infrastructure.database.models import (
    Document,
    DocumentChunk,
)
from app.infrastructure.repository.document_repository import DocumentRepository


class PostgresDocumentRepository(DocumentRepository):
    def __init__(self, db: Session):
        self.db = db

    def save_document(
        self,
        filename: str,
        chunks: list[str],
        embeddings: list[list[float]],
        *,
        token_counts: list[int],
        source_offsets: list[tuple[int, int]],
        page_numbers: list[int | None],
        logical_document_id: UUID | None = None,
        effective_from: datetime | None = None,
    ) -> SavedRevision:
        if not chunks or any(
            len(values) != len(chunks)
            for values in (embeddings, token_counts, source_offsets, page_numbers)
        ):
            raise ValueError("Expected matching chunks, embeddings and metadata")

        try:
            doc = Document(filename=filename)
            if logical_document_id is not None and effective_from is not None:
                previous = self._lock_latest_revision(logical_document_id)
                if effective_from <= previous.effective_from:
                    raise ValueError(
                        "effective_from must be later than the latest revision"
                    )
                previous.effective_to = effective_from
                self.db.flush()  # Close the old interval before the exclusion check.
                doc.logical_document_id = logical_document_id
                doc.version = previous.version + 1
                doc.effective_from = effective_from
            elif logical_document_id is not None or effective_from is not None:
                raise ValueError(
                    "Replacements require both logical_document_id and effective_from"
                )

            self.db.add(doc)
            self.db.flush()
            revision = SavedRevision(
                doc.id, doc.logical_document_id, doc.version, doc.effective_from
            )
            for index, chunk in enumerate(chunks):
                start_char, end_char = source_offsets[index]
                self.db.add(
                    DocumentChunk(
                        doc_id=doc.id,
                        chunk_index=index,
                        page_number=page_numbers[index],
                        content=chunk,
                        start_char=start_char,
                        end_char=end_char,
                        embedding=embeddings[index],
                        token_count=token_counts[index],
                    )
                )
            self.db.commit()
            return revision
        except Exception:
            self.db.rollback()
            raise

    def _lock_latest_revision(self, logical_document_id: UUID) -> Document:
        # Every writer locks the same stable row. A second query sees any edition
        # committed while this transaction was waiting for the lock.
        chain = Document.logical_document_id == logical_document_id
        first = self.db.scalar(
            select(Document.id).where(chain, Document.version == 1).with_for_update()
        )
        if first is None:
            raise ValueError("Unknown logical_document_id")

        return self.db.scalars(
            select(Document)
            .where(chain)
            .order_by(Document.version.desc())
            .limit(1)
            .with_for_update()
            .execution_options(populate_existing=True)
        ).one()

    def search(
        self,
        query_embedding: list[float],
        top_k: int,
        *,
        as_of: datetime | None = None,
    ) -> list[dict]:

        distance = DocumentChunk.embedding.cosine_distance(query_embedding)

        statement = (
            self._search_statement(distance.label("distance"), as_of)
            .order_by(distance, DocumentChunk.id)
            .limit(top_k)
        )
        return self._search_results(statement)

    def keyword_search(
        self,
        query: str,
        top_k: int,
        *,
        as_of: datetime | None = None,
    ) -> list[dict]:
        """English web syntax, descending cover-density rank, then stable chunk ID."""
        if not query.strip():
            raise ValueError("Query cannot be empty")
        if not 1 <= top_k <= 20:
            raise ValueError("top_k must be between 1 and 20")

        terms = func.websearch_to_tsquery("pg_catalog.english", query)
        rank = func.ts_rank_cd(DocumentChunk.search_vector, terms)
        statement = (
            self._search_statement(rank.label("score"), as_of)
            .where(DocumentChunk.search_vector.bool_op("@@")(terms))
            .order_by(rank.desc(), DocumentChunk.id)
            .limit(top_k)
        )
        return self._search_results(statement)

    def _search_statement(self, score, as_of: datetime | None):
        cutoff = as_of if as_of is not None else func.statement_timestamp()
        return (
            select(
                DocumentChunk.id.label("chunk_id"),
                Document.id.label("document_id"),
                Document.logical_document_id,
                Document.version,
                Document.effective_from,
                Document.effective_to,
                Document.filename,
                DocumentChunk.page_number,
                DocumentChunk.start_char,
                DocumentChunk.end_char,
                DocumentChunk.chunk_index,
                DocumentChunk.content,
                DocumentChunk.token_count,
                score,
            )
            .join(Document, Document.id == DocumentChunk.doc_id)
            .where(
                Document.effective_from <= cutoff,
                or_(Document.effective_to.is_(None), Document.effective_to > cutoff),
            )
        )

    def _search_results(self, statement) -> list[dict]:
        return [
            {
                **row,
                "doc_id": str(row.document_id),  # M1 clients
                "document_id": str(row.document_id),
                "logical_document_id": str(row.logical_document_id),
            }
            for row in self.db.execute(statement).mappings()
        ]
