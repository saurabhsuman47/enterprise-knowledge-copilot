from uuid import UUID

from fastapi import APIRouter, Depends, Form, UploadFile
from pydantic import AwareDatetime

from app.api.controller.upload import DocumentUploadController
from app.api.dependencies import get_document_upload_controller

router = APIRouter(prefix="/documents", tags=["Documents"])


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
