"""Summaries for the frozen M2 retrieval and answer reviews."""

from statistics import median


def summarize_retrieval(runs: list[dict]) -> dict:
    scored = [run for run in runs if run["score"] is not None]
    return {
        "answerable_questions": len(scored),
        "recall_at_5": sum(run["score"]["recall_at_5"] for run in scored)
        / len(scored)
        if scored
        else None,
        "mrr_at_5": sum(run["score"]["reciprocal_rank_at_5"] for run in scored)
        / len(scored)
        if scored
        else None,
        "median_latency_ms": median(run["elapsed_ms"] for run in runs)
        if runs
        else None,
    }


def summarize_answers(answers: list[dict], reviews: dict[str, dict]) -> dict:
    answerable = [row for row in answers if not row["expected_abstention"]]
    unanswerable = [row for row in answers if row["expected_abstention"]]
    assessed = [reviews[row["question_id"]] for row in answerable if row["question_id"] in reviews]
    references = [
        ref
        for row in answers
        for ref in row.get("references", [])
    ]
    claims = [
        claim
        for review in reviews.values()
        for claim in review.get("claims", [])
    ]
    return {
        "answer_correct": sum(review["answer_correct"] for review in assessed),
        "answerable_total": len(answerable),
        "unnecessary_refusals": sum(row.get("abstained", False) for row in answerable),
        "correct_abstentions": sum(row.get("abstained", False) for row in unanswerable),
        "unanswerable_total": len(unanswerable),
        "valid_references": sum(ref["valid"] for ref in references),
        "reference_total": len(references),
        "supported_claims": sum(claim["supported"] for claim in claims),
        "claim_total": len(claims),
    }
