from fastapi import APIRouter, Depends

from app.api.controller.chat import ChatController, ChatRequest
from app.api.dependencies import get_chat_controller

router = APIRouter(prefix="/chat", tags=["Chat"])


@router.post("")
def chat(
    request: ChatRequest,
    controller: ChatController = Depends(get_chat_controller),
):
    return controller.chat(request)
