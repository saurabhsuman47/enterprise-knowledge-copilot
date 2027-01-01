from datetime import datetime
from uuid import UUID

from fastapi import HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from app.service.ingestion.service import IngestionService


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

