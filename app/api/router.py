from fastapi import APIRouter

from app.api.controllers import chat, search, upload

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(upload.router)
api_router.include_router(search.router)
api_router.include_router(chat.router)
