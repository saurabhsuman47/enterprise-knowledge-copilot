from datetime import datetime

from app.infrastructure.repository.document_repository import DocumentRepository
from app.services.embeddings.service import generate_embedding


class SemanticSearch:
    def __init__(self, repository: DocumentRepository):
        self.repository = repository

    def search(
        self,
        query: str,
        top_k: int = 5,
        *,
        as_of: datetime | None = None,
    ) -> list[dict]:
        if not query.strip():
            raise ValueError("Query cannot be empty")
        if not 1 <= top_k <= 20:
            raise ValueError("top_k must be between 1 and 20")
        return self.repository.search(
            query_embedding=generate_embedding(query),
            top_k=top_k,
            as_of=as_of,
        )
