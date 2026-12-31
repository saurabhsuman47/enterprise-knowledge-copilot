from app.services.embeddings.service import get_embedding_model


def chunk_text(
    text: str,
    chunk_size: int,
    overlap: int,
) -> list[str]:
    return [text[start:end] for start, end in chunk_spans(text, chunk_size, overlap)]


def chunk_spans(
    text: str,
    chunk_size: int,
    overlap: int,
) -> list[tuple[int, int]]:
    """Return half-open character ranges in the original page or file text."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid overlap")

    if not text.strip():
        return []

    model = get_embedding_model()
    tokenizer = model.tokenizer
    limit = model.max_seq_length - tokenizer.num_special_tokens_to_add(pair=False)
    if chunk_size > limit:
        raise ValueError(
            f"chunk_size exceeds the model limit of {limit} content tokens"
        )

    offsets = tokenizer(
        text,
        add_special_tokens=False,
        truncation=False,
        return_offsets_mapping=True,
        verbose=False,
    )["offset_mapping"]

    spans = []
    start = 0
    while start < len(offsets):
        end = min(start + chunk_size, len(offsets))
        # A subword at a window boundary can tokenize differently on its own.
        while end > start:
            start_char, end_char = offsets[start][0], offsets[end - 1][1]
            chunk = text[start_char:end_char]
            ids = tokenizer(chunk, add_special_tokens=False, truncation=False)[
                "input_ids"
            ]
            if len(ids) <= chunk_size:
                break
            end -= 1
        else:
            raise ValueError("A token cannot fit in the configured chunk size")

        spans.append((start_char, end_char))
        if end == len(offsets):
            break
        start = max(start + 1, end - overlap)

    return spans
