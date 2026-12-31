from collections.abc import Callable

from app.services.generation.prompts.rag_prompt import build_rag_prompt


class ContextBuilder:
    def __init__(
        self,
        count_tokens: Callable[[str], int],
        model_token_limit: int,
        answer_token_limit: int,
        prompt_overhead_tokens: int = 0,
    ):
        if model_token_limit <= 0 or answer_token_limit <= 0:
            raise ValueError("Token limits must be positive")
        if prompt_overhead_tokens < 0:
            raise ValueError("Prompt overhead cannot be negative")
        self.count_tokens = count_tokens
        self.model_token_limit = model_token_limit
        self.answer_token_limit = answer_token_limit
        self.prompt_overhead_tokens = prompt_overhead_tokens

    def build(
        self,
        ranked_chunks: list[dict],
        instructions: str,
        question: str,
    ) -> tuple[str, dict[str, dict]]:
        """Pack ranked passages using the generation model's token counter."""
        available = (
            self.model_token_limit
            - self.answer_token_limit
            - self.prompt_overhead_tokens
        )
        if (
            self.count_tokens(f"{instructions}\n\n{build_rag_prompt(question, '')}")
            > available
        ):
            return "", {}

        passages: list[str] = []
        source_map: dict[str, dict] = {}
        seen_chunks: set[int] = set()

        for chunk in ranked_chunks:
            chunk_id = chunk["chunk_id"]
            if chunk_id in seen_chunks:
                continue
            seen_chunks.add(chunk_id)

            source_id = f"S{len(passages) + 1}"
            authority = chunk.get("authority")
            scope = chunk.get("scope")
            metadata = (
                f"Authority: {authority}; Scope: {scope}\n"
                if authority and scope
                else ""
            )
            passage = f"[{source_id}]\n{metadata}{chunk['content']}"
            proposed = "\n\n".join([*passages, passage])
            prompt = f"{instructions}\n\n{build_rag_prompt(question, proposed)}"
            if self.count_tokens(prompt) > available:
                continue

            passages.append(passage)
            source_map[source_id] = {
                key: chunk[key]
                for key in (
                    "chunk_id",
                    "document_id",
                    "logical_document_id",
                    "version",
                    "filename",
                    "page_number",
                    "start_char",
                    "end_char",
                    "chunk_index",
                    "content",
                )
            }
            if authority and scope:
                source_map[source_id]["authority"] = authority
                source_map[source_id]["scope"] = scope

        return "\n\n".join(passages), source_map
