from datetime import UTC, datetime
from typing import Literal

from app.infrastructure.repository.document_repository import DocumentRepository
from app.services.retrieval.fusion import reciprocal_rank_fusion
from app.services.retrieval.keyword_search import KeywordSearch
from app.services.retrieval.semantic_search import SemanticSearch

RetrievalMode = Literal["semantic", "keyword", "hybrid"]


class RetrievalService:
    def __init__(self, repository: DocumentRepository):
        self.semantic_search = SemanticSearch(repository)
        self.keyword_search = KeywordSearch(repository)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        *,
        as_of: datetime | None = None,
        mode: RetrievalMode = "semantic",
    ) -> list[dict]:
        if not query.strip():
            raise ValueError("Query cannot be empty")

        if not 1 <= top_k <= 20:
            raise ValueError("top_k must be between 1 and 20")
        if mode not in ("semantic", "keyword", "hybrid"):
            raise ValueError("mode must be semantic, keyword or hybrid")
        if as_of is not None and as_of.utcoffset() is None:
            raise ValueError("as_of requires a timezone")

        cutoff = as_of if as_of is not None else datetime.now(UTC)
        if mode == "keyword":
            return self.keyword_search.search(query, top_k, as_of=cutoff)

        # Hybrid retrieves up to 20 candidates from each list before fusion.
        candidates = 20 if mode == "hybrid" else top_k
        semantic_results = self.semantic_search.search(query, candidates, as_of=cutoff)
        if mode == "semantic":
            return semantic_results

        keyword_results = self.keyword_search.search(query, candidates, as_of=cutoff)
        return reciprocal_rank_fusion([semantic_results, keyword_results])[:top_k]
