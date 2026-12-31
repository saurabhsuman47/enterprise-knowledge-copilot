# M2 evaluation — first locked run

Synthetic corpus: 8 documents; 20 questions (12 development, 8 held-out).
Dataset version 1; cutoff `2027-01-02T00:00:00+00:00`; top_k=5.
The corpus was ingested and re-chunked in a disposable PostgreSQL schema; the application tables were unchanged.

## Retrieval

Size and overlap were selected on development questions only. The model and cutoff were fixed.

| Development hybrid configuration | Recall@5 | MRR@5 | Median latency |
|---|---:|---:|---:|
| 128/30 | 100% | 1.000 | 18.62 ms |
| 200/30 | 100% | 1.000 | 12.48 ms |
| 200/0 | 100% | 1.000 | 11.27 ms |

Selected 200 tokens with 0 overlap. Recall and MRR tied, so median latency broke the tie.

| Held-out mode | Recall@5 | MRR@5 | Median latency |
|---|---:|---:|---:|
| semantic | 100% | 0.806 | 10.23 ms |
| keyword | 17% | 0.167 | 1.56 ms |
| hybrid | 100% | 0.889 | 11.89 ms |

Held-out hybrid Recall@5 target ≥80%: pass (6/6 answerable questions).

## Chat

### Development

- Answer correctness: 5/11 (45%).
- Correct abstentions: 1/1 (100%).
- Unnecessary refusals: 0/11 (0%).
- Valid references among returned answers: 9/9 (100%).
- Supported claims in returned answers: 9/12 (75%).
- Rejected chat responses: 6/12.
- Median chat latency: 683 ms.

### Held Out

- Answer correctness: 3/6 (50%).
- Correct abstentions: 2/2 (100%).
- Unnecessary refusals: 0/6 (0%).
- Valid references among returned answers: 4/4 (100%).
- Supported claims in returned answers: 4/4 (100%).
- Rejected chat responses: 3/8.
- Median chat latency: 656 ms.

## Failure review

All 9 rejected responses raised `InvalidCitationError`: the model omitted a citation or left a factual sentence uncited. The API rejects these answers; they count as incorrect, not as abstentions.
The first downtime answer contains three expanded claims that its cited passages do not establish; see `reviews.json`.

The cited-reference check verifies IDs against passages supplied to the model. Claim support was reviewed separately against the returned passage text.

## Token usage and limits

Estimated prompt tokens: 12339 across 20 questions. Visible output tokens are estimated only for returned answers. The provider adapter does not expose billed input, output or reasoning token counts; these estimates are not billing usage.
This is a small synthetic corpus and one model run. Held-out questions were not used to select settings.

## Acceptance check

| Criterion | Result |
|---|---|
| PDF, TXT and Markdown upload | Pass: existing integration suite |
| Semantic, keyword and hybrid search | Pass: all three scored on the same corpus |
| At least 20 questions | Pass: 12 development and 8 held-out |
| Held-out hybrid Recall@5 ≥80% | Pass: 6/6 (100%) |
| Valid references in returned answers 100% | Pass: 4/4; three other held-out answers were rejected for citation errors |
| Held-out correct abstention ≥90% | Pass: 2/2 (100%) |
| Held-out answer correctness ≥80% | Fail: 3/6 (50%) |
| Held-out supported claims ≥90% | Pass: 4/4 (100%) in returned answers |
| Held-out unnecessary refusals ≤10% | Pass: 0/6 (0%) |
| API, schema and integration checks | Pass: 40 existing integration checks |
| Actual provider token usage | Gap: adapter did not retain usage; estimates are in `tokens.json` |

## Reproduce

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -m scripts.evaluate_m2 --retrieval-only --output data/evaluation/results/m2_replay
HF_HUB_OFFLINE=1 .venv/bin/python -m scripts.evaluate_m2 --chat-only --output data/evaluation/results/m2_replay
```

The chat command makes live Groq calls. Review those new answers against their cited passages before adding reviews.json and generating a new report.
