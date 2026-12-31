"""Passage-level retrieval metrics independent of chunk boundaries."""


def _covered(label: dict, results: list[dict]) -> bool:
    spans = sorted(
        (row["start_char"], row["end_char"])
        for row in results
        if row["document_id"] == label["document_id"]
        and row["page_number"] == label["page_number"]
        and row["start_char"] is not None
        and row["end_char"] is not None
    )
    end = label["start_char"]
    for start, stop in spans:
        if start > end:
            break
        end = max(end, stop)
        if end >= label["end_char"]:
            return True
    return False


def score_retrieval(
    evidence_ids: list[str], labels: dict[str, dict], results: list[dict]
) -> dict:
    """Recall@5 counts all facts; MRR@5 uses the first completely covered fact."""
    if not evidence_ids:
        raise ValueError("Retrieval metrics require an answerable question")
    top_five = results[:5]
    covered = [item for item in evidence_ids if _covered(labels[item], top_five)]
    first_rank = next(
        (
            rank
            for rank in range(1, len(top_five) + 1)
            if any(_covered(labels[item], top_five[:rank]) for item in evidence_ids)
        ),
        None,
    )
    return {
        "covered_evidence_ids": covered,
        "recall_at_5": len(covered) / len(evidence_ids),
        "first_rank": first_rank,
        "reciprocal_rank_at_5": 1 / first_rank if first_rank else 0.0,
    }
