from fastapi import Depends
from sqlalchemy.orm import Session

from app.api.v1.documents import DocumentController
from app.api.v1.search import SearchController
from app.infrastructure.database.connection import get_db
from app.infrastructure.repository.document_repository import DocumentRepository
from app.infrastructure.repository.postgres_document_repository import (
    PostgresDocumentRepository,
)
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
