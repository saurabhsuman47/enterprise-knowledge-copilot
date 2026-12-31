from uuid import UUID

from fastapi import APIRouter, Depends, Form, UploadFile
from pydantic import AwareDatetime

from app.api.dependencies import get_document_controller, get_search_controller
from app.api.v1.documents import DocumentController
from app.api.v1.search import SearchController, SearchRequest

api_router = APIRouter(prefix="/api/v1")


@api_router.post("/documents/upload", tags=["Documents"])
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
    controller: DocumentController = Depends(get_document_controller),
):
    return await controller.upload_document(file, logical_document_id, effective_from)


@api_router.post("/search", tags=["Search"])
def search(
    request: SearchRequest,
    controller: SearchController = Depends(get_search_controller),
):
    return controller.search(request)
