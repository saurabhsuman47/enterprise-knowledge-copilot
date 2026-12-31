from fastapi import APIRouter, Depends, HTTPException
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    PermissionDeniedError,
    RateLimitError,
)
from pydantic import AwareDatetime, BaseModel, Field

from app.api.dependencies import get_rag_service
from app.infrastructure.llm.providers.openai_provider import EmptyLLMResponseError
from app.services.generation.citation_validator import InvalidCitationError
from app.services.generation.service import RAGService
from app.services.retrieval.service import RetrievalMode

router = APIRouter(prefix="/chat", tags=["Chat"])


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    mode: RetrievalMode = "hybrid"
    as_of: AwareDatetime | None = None


class ChatController:
    def __init__(self, service: RAGService):
        self.service = service

    def chat(self, request: ChatRequest):
        try:
            return self.service.ask(
                request.question,
                top_k=request.top_k,
                mode=request.mode,
                as_of=request.as_of,
            )
        except (AuthenticationError, PermissionDeniedError) as exc:
            raise HTTPException(503, "LLM credentials rejected") from exc
        except RateLimitError as exc:
            raise HTTPException(503, "LLM provider rate limit exceeded") from exc
        except APITimeoutError as exc:
            raise HTTPException(504, "LLM provider timed out") from exc
        except APIConnectionError as exc:
            raise HTTPException(503, "LLM provider unavailable") from exc
        except (
            BadRequestError,
            APIStatusError,
            EmptyLLMResponseError,
            InvalidCitationError,
        ) as exc:
            raise HTTPException(502, "LLM response could not be used") from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc


def get_chat_controller(
    service: RAGService = Depends(get_rag_service),
) -> ChatController:
    return ChatController(service)


@router.post("")
def chat(
    request: ChatRequest,
    controller: ChatController = Depends(get_chat_controller),
):
    return controller.chat(request)
