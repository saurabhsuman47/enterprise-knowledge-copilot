from abc import ABC, abstractmethod
from datetime import datetime
from uuid import UUID

from app.entities import SavedRevision


class DocumentRepository(ABC):
    @abstractmethod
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
        pass

    @abstractmethod
    def search(
        self,
        query_embedding: list[float],
        top_k: int,
        *,
        as_of: datetime | None = None,
    ) -> list[dict]:
        pass

    @abstractmethod
    def keyword_search(
        self,
        query: str,
        top_k: int,
        *,
        as_of: datetime | None = None,
    ) -> list[dict]:
        pass
