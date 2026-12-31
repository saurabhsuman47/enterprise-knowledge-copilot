from fastapi import APIRouter, Depends, HTTPException
from pydantic import AwareDatetime, BaseModel, Field

from app.api.dependencies import get_retrieval_service
from app.services.retrieval.service import RetrievalMode, RetrievalService

router = APIRouter(prefix="/search", tags=["Search"])


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    mode: RetrievalMode = "semantic"
    as_of: AwareDatetime | None = Field(
        default=None,
        description="Return revisions active at this instant. Defaults to now.",
    )


class SearchController:
    def __init__(self, service: RetrievalService):
        self.service = service

    def search(self, request: SearchRequest):
        try:
            results = self.service.retrieve(
                request.query,
                request.top_k,
                as_of=request.as_of,
                mode=request.mode,
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

        return {
            "query": request.query,
            "results": results,
        }


def get_search_controller(
    service: RetrievalService = Depends(get_retrieval_service),
) -> SearchController:
    return SearchController(service)


@router.post("")
def search(
    request: SearchRequest,
    controller: SearchController = Depends(get_search_controller),
):
    return controller.search(request)
