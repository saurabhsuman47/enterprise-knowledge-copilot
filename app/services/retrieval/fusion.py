def reciprocal_rank_fusion(
    ranked_lists: list[list[dict]],
    k: int = 60,
) -> list[dict]:
    """Combine rankings by chunk ID using 1 / (k + rank), starting at rank 1."""
    if k < 0:
        raise ValueError("k must be nonnegative")

    chunks: dict[int, dict] = {}
    scores: dict[int, float] = {}
    for results in ranked_lists:
        for rank, result in enumerate(results, start=1):
            chunk_id = result["chunk_id"]
            chunks.setdefault(chunk_id, result)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (k + rank)

    ordered_ids = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
    return [
        {**chunks[chunk_id], "rrf_score": scores[chunk_id]} for chunk_id in ordered_ids
    ]
