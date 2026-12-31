from functools import lru_cache

from sentence_transformers import SentenceTransformer

from app.core.config import get_settings


@lru_cache
def get_embedding_model():
    settings = get_settings()

    return SentenceTransformer(
        settings.embedding_model,
        device=settings.embedding_device,
    )


def generate_embeddings(
    texts: list[str],
) -> list[list[float]]:

    if not texts:
        return []

    model = get_embedding_model()

    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        batch_size=32,
        show_progress_bar=False,
    )

    return vectors.tolist()


def generate_embedding(text: str) -> list[float]:
    return generate_embeddings([text])[0]


def count_tokens(texts: list[str]) -> list[int]:
    """Count full chunk content, excluding the encoder's special tokens."""
    tokenizer = get_embedding_model().tokenizer
    encoded = tokenizer(texts, add_special_tokens=False, truncation=False)
    return [len(ids) for ids in encoded["input_ids"]]
