import pytest

from app.services.embeddings.service import count_tokens, get_embedding_model
from app.services.ingestion.chunking import chunk_text


def test_token_windows_and_overlap():
    words = ["leave"] * 250 + ["holiday"] * 250
    chunks = chunk_text(" ".join(words), 250, 30)
    assert count_tokens(chunks) == [250, 250, 60]
    assert chunks[1].split() == words[220:470]
    assert chunks[-1].split() == words[440:]


def test_exact_window_preserves_formatting():
    text = "leave\n\nholiday  " + " ".join(["days"] * 248)
    assert chunk_text(text, 250, 30) == [text]
    assert chunk_text("  \n", 250, 30) == []


def test_subword_windows_fit_encoder():
    model = get_embedding_model()
    text = "Reimbursement for E1045_API-v2.3. " * 100
    chunks = chunk_text(text, 250, 30)
    assert len(chunks) > 1
    for chunk in chunks:
        ids = model.tokenizer(chunk, add_special_tokens=True, truncation=False)[
            "input_ids"
        ]
        assert len(ids) <= model.max_seq_length
    assert chunks[-1].endswith("v2.3.")


@pytest.mark.parametrize("size, overlap", [(255, 30), (250, 250), (250, -1), (0, 0)])
def test_invalid_windows(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("leave", size, overlap)
