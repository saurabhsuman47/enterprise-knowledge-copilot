from datetime import datetime
from uuid import UUID

from fastapi import APIRouter, Depends, Form, HTTPException, UploadFile
from pydantic import AwareDatetime
from starlette.concurrency import run_in_threadpool

from app.api.dependencies import get_ingestion_service
from app.services.ingestion.service import IngestionService

router = APIRouter(prefix="/documents", tags=["Documents"])


class DocumentUploadController:
    def __init__(self, service: IngestionService):
        self.service = service

    async def upload_document(
        self,
        file: UploadFile,
        logical_document_id: UUID | None = None,
        effective_from: datetime | None = None,
    ):
        if not file.filename:
            raise HTTPException(400, "Filename is required")

        raw = await file.read(5 * 1024 * 1024 + 1)

        if len(raw) > 5 * 1024 * 1024:
            raise HTTPException(413, "File too large")

        try:
            return await run_in_threadpool(
                self.service.ingest_document,
                file.filename,
                raw,
                logical_document_id=logical_document_id,
                effective_from=effective_from,
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc


def get_document_upload_controller(
    service: IngestionService = Depends(get_ingestion_service),
) -> DocumentUploadController:
    return DocumentUploadController(service)


@router.post("/upload")
async def upload_document(
    file: UploadFile,
    logical_document_id: UUID | None = Form(
        None,
        description="For replacements, use the original upload's logical_document_id.",
    ),
    effective_from: AwareDatetime | None = Form(
        None,
        description="Replacement start, including timezone. Must follow the latest edition.",
    ),
    controller: DocumentUploadController = Depends(get_document_upload_controller),
):
    return await controller.upload_document(file, logical_document_id, effective_from)
