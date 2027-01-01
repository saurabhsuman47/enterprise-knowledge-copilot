# M2 evaluation — new held-out set

Dataset version 2 contains the same eight synthetic documents and 12 development questions as the frozen baseline, plus eight new held-out questions (six answerable, two unanswerable). The earlier held-out questions were used in citation diagnostics and are excluded here. Source hashes, evidence spans, question criteria and the fixed `2027-01-02T00:00:00+00:00` cutoff are in `../../dataset_v2.json`.

The run ingested the corpus into a disposable PostgreSQL schema. It used `top_k=5`, the same local MiniLM encoder and the configured Groq model. Development retrieval selected 200-token chunks with 30-token overlap. The original baseline selected 200/0; this run's latency tie-break chose 200/30. The application tables were unchanged.

| Held-out measure | Result | M2 target |
|---|---:|---:|
| Hybrid evidence Recall@5 | 6/6 (100%) | ≥80% |
| Hybrid MRR@5 | 0.917 | — |
| Hybrid median retrieval latency | 8.52 ms | — |
| Answer correctness after passage review | 5/6 (83%) | ≥80% |
| Correct abstentions | 2/2 (100%) | ≥90% |
| Valid citation references in returned answers | 7/7 (100%) | 100% |
| Supported factual claims | 6/8 (75%) | ≥90% |
| Rejected chat responses | 0/8 | — |

The 12 development chats had 11/11 correct answers to answerable questions, 1/1 correct abstention and no citation rejection. `answers.json` contains the complete generated responses and source passages. `reviews.json` records the manual answer and claim-support assessment. The original frozen run remains in `../m2/`; its 3/6 held-out score is not directly comparable because this run uses different unseen questions and provider output can vary.

## Failure review

For `held2-downtime-owner`, the answer included the requested named-owner action from `downtime.md` and cited it correctly. Its first two sentences generalized E2072-specific work-order and weekly-review instructions to all recurring downtime causes. The cited E2072 passage does not establish that general policy. This answer is marked incorrect, with two unsupported claims. Citation ID validation alone cannot catch this scope error.

## Token visibility

`tokens.json` estimates 14,148 prompt tokens and 670 visible answer tokens across 20 questions. The provider adapter does not retain billed token counts, so these are not usage or cost figures.

## Reproduce

Run `scripts.evaluate_m2` with `--dataset data/evaluation/dataset_v2.json` and a fresh `--output` directory. The script performs retrieval and live chat in a disposable schema. Review the new answers against their cited passages before assigning correctness and claim-support scores; rerunning the same questions is a regression check, not a new held-out test.
