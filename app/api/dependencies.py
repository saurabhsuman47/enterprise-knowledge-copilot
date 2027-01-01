from functools import lru_cache

import tiktoken
from fastapi import Depends, HTTPException
from sqlalchemy.orm import Session

from app.api.controller.chat import ChatController
from app.api.controller.search import SearchController
from app.api.controller.upload import DocumentUploadController
from app.core.config import get_settings
from app.infrastructure.database.connection import get_db
from app.infrastructure.llm.llm_provider import LLMProvider
from app.infrastructure.llm.provider.openai_provider import OpenAIProvider
from app.infrastructure.repository.document_repository import DocumentRepository
from app.infrastructure.repository.postgres_document_repository import (
    PostgresDocumentRepository,
)
from app.orch.rag import RAGService
from app.service.generation.context_builder import ContextBuilder
from app.service.ingestion.service import IngestionService
from app.service.retrieval.service import RetrievalService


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



def get_document_upload_controller(
    service: IngestionService = Depends(get_ingestion_service),
) -> DocumentUploadController:
    return DocumentUploadController(service)


def get_search_controller(
    service: RetrievalService = Depends(get_retrieval_service),
) -> SearchController:
    return SearchController(service)


def get_chat_controller(
    service: RAGService = Depends(get_rag_service),
) -> ChatController:
    return ChatController(service)
