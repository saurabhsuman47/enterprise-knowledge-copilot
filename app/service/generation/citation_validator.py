import re

from app.service.generation.prompt.rag_prompt import FALLBACK_ANSWER

SOURCE_ID = re.compile(r"\[S[1-9][0-9]*\]")
SOURCE_REFERENCE = re.compile(r"\[S[^\]]*\]")
ALTERNATE_SOURCE_ID = re.compile(r"[ \t]*【(S[1-9][0-9]*)】")
SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


class InvalidCitationError(ValueError):
    """The generated answer cites unavailable evidence or omits citations."""

    def __init__(
        self,
        message: str,
        *,
        raw_answer: str | None = None,
        source_map: dict[str, dict] | None = None,
    ):
        super().__init__(message)
        self.raw_answer = raw_answer
        self.source_map = source_map


def validate_and_format(
    answer: str,
    source_map: dict[str, dict],
    mode: str,
) -> dict:
    answer = ALTERNATE_SOURCE_ID.sub(r" [\1]", answer)
    if answer.strip() == FALLBACK_ANSWER:
        return {
            "answer": FALLBACK_ANSWER,
            "sources": [],
            "retrieval_strategy": mode,
        }

    references = SOURCE_REFERENCE.findall(answer)
    if any(SOURCE_ID.fullmatch(reference) is None for reference in references):
        raise InvalidCitationError("Malformed source citation")

    cited_ids = list(dict.fromkeys(references))
    if not cited_ids:
        raise InvalidCitationError("The answer contains no source citations")

    for sentence in SENTENCE_BREAK.split(answer.strip()):
        if sentence.strip() and not SOURCE_ID.search(sentence):
            raise InvalidCitationError("The answer contains an uncited statement")

    unknown = [
        source_id for source_id in cited_ids if source_id[1:-1] not in source_map
    ]
    if unknown:
        raise InvalidCitationError(f"Unknown source citation: {unknown[0]}")

    return {
        "answer": answer,
        "sources": [
            {"source_id": source_id[1:-1], **source_map[source_id[1:-1]]}
            for source_id in cited_ids
        ],
        "retrieval_strategy": mode,
    }
