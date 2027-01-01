from datetime import datetime

from app.infrastructure.llm.llm_provider import LLMProvider
from app.service.generation.citation_validator import (
    InvalidCitationError,
    validate_and_format,
)
from app.service.generation.context_builder import ContextBuilder
from app.service.generation.prompt.rag_prompt import (
    FALLBACK_ANSWER,
    SYSTEM_PROMPT,
    build_rag_prompt,
)
from app.service.retrieval.service import RetrievalMode, RetrievalService


class RAGService:
    def __init__(
        self,
        retriever: RetrievalService,
        llm: LLMProvider,
        context_builder: ContextBuilder,
    ):
        self.retriever = retriever
        self.llm = llm
        self.context_builder = context_builder

    def ask(
        self,
        question: str,
        top_k: int = 5,
        *,
        mode: RetrievalMode = "hybrid",
        as_of: datetime | None = None,
    ) -> dict:
        chunks = self.retriever.retrieve(
            question,
            top_k=top_k,
            mode=mode,
            as_of=as_of,
        )
        context, source_map = self.context_builder.build(
            chunks,
            instructions=SYSTEM_PROMPT,
            question=question,
        )
        if not source_map:
            return validate_and_format(FALLBACK_ANSWER, {}, mode)

        answer = self.llm.generate(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=build_rag_prompt(question, context),
        )
        try:
            return validate_and_format(answer, source_map, mode)
        except InvalidCitationError as exc:
            raise InvalidCitationError(
                str(exc), raw_answer=answer, source_map=source_map
            ) from exc
