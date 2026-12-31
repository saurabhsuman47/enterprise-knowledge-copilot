from functools import lru_cache

import tiktoken
from fastapi import Depends, HTTPException
from sqlalchemy.orm import Session

from app.api.v1.chat import ChatController
from app.api.v1.documents import DocumentController
from app.api.v1.search import SearchController
from app.core.config import get_settings
from app.infrastructure.database.connection import get_db
from app.infrastructure.llm.llm_provider import LLMProvider
from app.infrastructure.llm.providers.openai_provider import OpenAIProvider
from app.infrastructure.repository.document_repository import DocumentRepository
from app.infrastructure.repository.postgres_document_repository import (
    PostgresDocumentRepository,
)
from app.services.generation.context_builder import ContextBuilder
from app.services.generation.service import RAGService
from app.services.ingestion.service import IngestionService
from app.services.retrieval.service import RetrievalService


def get_document_repository(db: Session = Depends(get_db)) -> DocumentRepository:
    return PostgresDocumentRepository(db)


def get_ingestion_service(
    repository: DocumentRepository = Depends(get_document_repository),
) -> IngestionService:
    return IngestionService(repository)


def get_retrieval_service(
    repository: DocumentRepository = Depends(get_document_repository),
) -> RetrievalService:
    return RetrievalService(repository)


def get_document_controller(
    service: IngestionService = Depends(get_ingestion_service),
) -> DocumentController:
    return DocumentController(service)


def get_search_controller(
    service: RetrievalService = Depends(get_retrieval_service),
) -> SearchController:
    return SearchController(service)


@lru_cache
def get_llm_provider() -> LLMProvider:
    try:
        return OpenAIProvider.from_settings()
    except ValueError as exc:
        raise HTTPException(503, str(exc)) from exc


@lru_cache
def get_context_builder() -> ContextBuilder:
    settings = get_settings()
    if not settings.llm_model or not settings.llm_context_limit:
        raise HTTPException(503, "LLM_MODEL and LLM_CONTEXT_LIMIT are required")
    try:
        encoding = (
            tiktoken.get_encoding(settings.llm_token_encoding)
            if settings.llm_token_encoding
            else tiktoken.encoding_for_model(settings.llm_model)
        )
    except (KeyError, ValueError) as exc:
        raise HTTPException(503, "Configure LLM_TOKEN_ENCODING for this model") from exc
    return ContextBuilder(
        count_tokens=lambda text: len(encoding.encode(text)),
        model_token_limit=settings.llm_context_limit,
        answer_token_limit=settings.llm_output_limit,
        prompt_overhead_tokens=16,
    )


def get_rag_service(
    retriever: RetrievalService = Depends(get_retrieval_service),
    llm: LLMProvider = Depends(get_llm_provider),
    context_builder: ContextBuilder = Depends(get_context_builder),
) -> RAGService:
    return RAGService(retriever, llm, context_builder)


def get_chat_controller(
    service: RAGService = Depends(get_rag_service),
) -> ChatController:
    return ChatController(service)
