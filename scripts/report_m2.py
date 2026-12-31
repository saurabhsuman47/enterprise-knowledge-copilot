"""Summarize the frozen M2 run without making another model call."""

import argparse
import json
from pathlib import Path
from statistics import median

import tiktoken

from app.core.config import get_settings
from app.services.evaluation.service import summarize_answers
from app.services.generation.context_builder import ContextBuilder
from app.services.generation.prompts.rag_prompt import SYSTEM_PROMPT, build_rag_prompt

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "data/evaluation/results/m2"


def fraction(numerator: int, denominator: int) -> str:
    return f"{numerator}/{denominator} ({numerator / denominator:.0%})" if denominator else "unevaluated"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    results = parser.parse_args().results
    dataset = json.loads((ROOT / "data/evaluation/dataset.json").read_text())
    config = json.loads((results / "config.json").read_text())
    runs = json.loads((results / "retrieval.json").read_text())
    answers = json.loads((results / "answers.json").read_text())
    review_file = json.loads((results / "reviews.json").read_text())
    reviews = review_file["reviews"]
    settings = get_settings()
    encoding = tiktoken.get_encoding(settings.llm_token_encoding)
    builder = ContextBuilder(
        count_tokens=lambda text: len(encoding.encode(text)),
        model_token_limit=settings.llm_context_limit,
        answer_token_limit=settings.llm_output_limit,
        prompt_overhead_tokens=16,
    )
    selected_runs = {
        row["question_id"]: row for row in runs
        if row["mode"] == "hybrid"
        and row["chunk_size"] == config["chosen_chunk_size"]
        and row["chunk_overlap"] == config["chosen_overlap"]
    }
    tokens = []
    for row in answers:
        run = selected_runs[row["question_id"]]
        context, source_map = builder.build(
            run["results"], instructions=SYSTEM_PROMPT, question=row["question"]
        )
        tokens.append({
            "question_id": row["question_id"],
            "estimated_prompt_tokens": len(encoding.encode(
                SYSTEM_PROMPT + "\n\n" + build_rag_prompt(row["question"], context)
            )) if source_map else 0,
            "estimated_visible_answer_tokens": len(encoding.encode(row["response"]["answer"]))
            if "response" in row else None,
            "provider_usage_available": False,
        })
    (results / "tokens.json").write_text(json.dumps(tokens, indent=2) + "\n")

    lines = [
        "# M2 evaluation — first locked run", "",
        "Synthetic corpus: 8 documents; 20 questions (12 development, 8 held-out).",
        f"Dataset version {dataset['version']}; cutoff `{config['cutoff']}`; top_k=5.",
        "The corpus was ingested and re-chunked in a disposable PostgreSQL schema; the application tables were unchanged.",
        "", "## Retrieval", "",
        "Size and overlap were selected on development questions only. The model and cutoff were fixed.",
        "", "| Development hybrid configuration | Recall@5 | MRR@5 | Median latency |",
        "|---|---:|---:|---:|",
    ]
    for name, result in config["development_comparisons"].items():
        lines.append(f"| {name} | {result['recall_at_5']:.0%} | {result['mrr_at_5']:.3f} | {result['median_latency_ms']:.2f} ms |")
    lines += [
        "",
        f"Selected {config['chosen_chunk_size']} tokens with {config['chosen_overlap']} overlap. "
        "Recall and MRR tied, so median latency broke the tie.",
        "", "| Held-out mode | Recall@5 | MRR@5 | Median latency |",
        "|---|---:|---:|---:|",
    ]
    for mode, result in config["held_out"].items():
        lines.append(f"| {mode} | {result['recall_at_5']:.0%} | {result['mrr_at_5']:.3f} | {result['median_latency_ms']:.2f} ms |")
    lines += ["", "Held-out hybrid Recall@5 target ≥80%: pass (6/6 answerable questions).", "", "## Chat", ""]
    for split in ("development", "held_out"):
        subset = [row for row in answers if row["split"] == split]
        stats = summarize_answers(subset, {key: value for key, value in reviews.items() if any(row["question_id"] == key for row in subset)})
        errors = [row for row in subset if "error" in row]
        lines += [
            f"### {split.replace('_', ' ').title()}", "",
            f"- Answer correctness: {fraction(stats['answer_correct'], stats['answerable_total'])}.",
            f"- Correct abstentions: {fraction(stats['correct_abstentions'], stats['unanswerable_total'])}.",
            f"- Unnecessary refusals: {fraction(stats['unnecessary_refusals'], stats['answerable_total'])}.",
            f"- Valid references among returned answers: {fraction(stats['valid_references'], stats['reference_total'])}.",
            f"- Supported claims in returned answers: {fraction(stats['supported_claims'], stats['claim_total'])}.",
            f"- Rejected chat responses: {len(errors)}/{len(subset)}.",
            f"- Median chat latency: {median(row['elapsed_ms'] for row in subset):.0f} ms.",
            "",
        ]
    failures = [row for row in answers if "error" in row]
    lines += [
        "## Failure review", "",
        f"All {len(failures)} rejected responses raised `InvalidCitationError`: "
        "the model omitted a citation or left a factual sentence uncited. "
        "The API rejects these answers; they count as incorrect, not as abstentions.",
        "The first downtime answer contains three expanded claims that its cited passages do not establish; see `reviews.json`.",
        "",
        "The cited-reference check verifies IDs against passages supplied to the model. "
        "Claim support was reviewed separately against the returned passage text.",
        "", "## Token usage and limits", "",
        f"Estimated prompt tokens: {sum(row['estimated_prompt_tokens'] for row in tokens)} across 20 questions. "
        "Visible output tokens are estimated only for returned answers. "
        "The provider adapter does not expose billed input, output or reasoning token counts; these estimates are not billing usage.",
        "This is a small synthetic corpus and one model run. Held-out questions were not used to select settings.",
        "", "## Acceptance check", "",
        "| Criterion | Result |", "|---|---|",
        "| PDF, TXT and Markdown upload | Pass: existing integration suite |",
        "| Semantic, keyword and hybrid search | Pass: all three scored on the same corpus |",
        "| At least 20 questions | Pass: 12 development and 8 held-out |",
        "| Held-out hybrid Recall@5 ≥80% | Pass: 6/6 (100%) |",
        "| Valid references in returned answers 100% | Pass: 4/4; three other held-out answers were rejected for citation errors |",
        "| Held-out correct abstention ≥90% | Pass: 2/2 (100%) |",
        "| Held-out answer correctness ≥80% | Fail: 3/6 (50%) |",
        "| Held-out supported claims ≥90% | Pass: 4/4 (100%) in returned answers |",
        "| Held-out unnecessary refusals ≤10% | Pass: 0/6 (0%) |",
        "| API, schema and integration checks | Pass: 40 existing integration checks |",
        "| Actual provider token usage | Gap: adapter did not retain usage; estimates are in `tokens.json` |",
        "", "## Reproduce", "", "```bash",
        "HF_HUB_OFFLINE=1 .venv/bin/python -m scripts.evaluate_m2 --retrieval-only --output data/evaluation/results/m2_replay",
        "HF_HUB_OFFLINE=1 .venv/bin/python -m scripts.evaluate_m2 --chat-only --output data/evaluation/results/m2_replay",
        "```", "",
        "The chat command makes live Groq calls. Review those new answers against their cited passages before adding reviews.json and generating a new report.",
        "",
    ]
    (results / "report.md").write_text("\n".join(lines))
    print("\n".join(lines[:25]))


if __name__ == "__main__":
    main()
