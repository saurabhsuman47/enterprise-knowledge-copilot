from datetime import datetime
from uuid import UUID

from app.core.config import get_settings
from app.infrastructure.repository.document_repository import DocumentRepository
from app.services.embeddings.service import count_tokens, generate_embeddings
from app.services.ingestion.chunking import chunk_spans
from app.services.ingestion.parsers import get_parser


class IngestionService:
    def __init__(self, repository: DocumentRepository):
        self.repository = repository

    def ingest_document(
        self,
        filename: str,
        content: bytes | str,
        *,
        logical_document_id: UUID | None = None,
        effective_from: datetime | None = None,
    ) -> dict:
        if (logical_document_id is None) != (effective_from is None):
            raise ValueError(
                "Replacements require both logical_document_id and effective_from"
            )
        if effective_from is not None and effective_from.utcoffset() is None:
            raise ValueError("effective_from requires a timezone")
        settings = get_settings()

        data = content.encode("utf-8") if isinstance(content, str) else content
        document = get_parser(filename).parse(filename, data)

        chunks = []
        spans = []
        page_numbers = []
        for page in document.pages:
            for start, end in chunk_spans(
                page.text, settings.chunk_size, settings.chunk_overlap
            ):
                chunks.append(page.text[start:end])
                spans.append((start, end))
                page_numbers.append(page.page_number)

        if not chunks:
            raise ValueError("Document has no usable content")

        revision = self.repository.save_document(
            filename=filename,
            chunks=chunks,
            embeddings=generate_embeddings(chunks),
            token_counts=count_tokens(chunks),
            source_offsets=spans,
            page_numbers=page_numbers,
            logical_document_id=logical_document_id,
            effective_from=effective_from,
        )

        return {
            "document_id": str(revision.document_id),
            "logical_document_id": str(revision.logical_document_id),
            "version": revision.version,
            "effective_from": revision.effective_from.isoformat(),
            "filename": filename,
            "chunks_created": len(chunks),
        }
