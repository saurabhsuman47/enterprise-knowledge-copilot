from fastapi import APIRouter, Depends

from app.api.controller.search import SearchController, SearchRequest
from app.api.dependencies import get_search_controller

router = APIRouter(prefix="/search", tags=["Search"])


@router.post("")
def search(
    request: SearchRequest,
    controller: SearchController = Depends(get_search_controller),
):
    return controller.search(request)
