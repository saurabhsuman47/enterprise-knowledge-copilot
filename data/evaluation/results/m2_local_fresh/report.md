# M2 fresh local-database evaluation

This run seeded five new synthetic Markdown documents through the application ingestion service into the existing local PostgreSQL database. Each produced one stored chunk. Search ran against the full local database, including documents that were already there. No disposable schema was created, and the new rows remain available through Swagger.

The frozen [dataset](../../dataset_v3.json) contains 20 new questions: 12 development and 8 held-out. No retrieval or prompt setting was changed after seeing these answers. The run used the cutoff, model and source revision IDs in [config.json](config.json), with `top_k=5` and the local 250-token, 30-token-overlap chunk settings. Raw rankings and answers are in [retrieval.json](retrieval.json) and [answers.json](answers.json); the passage review is in [reviews.json](reviews.json).

| Measure | Development | Held-out |
|---|---:|---:|
| Answerable questions | 11 | 6 |
| Semantic evidence Recall@5 | 11/11 | 6/6 |
| Keyword evidence Recall@5 | 3/11 | 2/6 |
| Hybrid evidence Recall@5 | 11/11 | 6/6 |
| Correct answers with required facts | 11/11 | 6/6 |
| Strict exact-phrase abstentions | 1/1 | 1/2 |
| Median chat latency | 635 ms | 620 ms |

All 20 chat requests completed without a provider or citation-validation error. All 18 returned citation references resolved to passages sent to the model. Manual review marked 17/18 factual answers as fully supported by their cited passages. One development answer correctly gave the three required C3142 actions but added “equipment record”; the source specifies an **incident record**. That extra location claim was counted as unsupported.

The held-out abstention score needs care. The question about a shift-handover acknowledgement time was labelled unanswerable, yet its source explicitly says it specifies **no fixed number of minutes**. The model cited that passage and answered accordingly. The frozen strict score is 1/2, while the only clean held-out no-answer case abstained (1/1). The original label and response are preserved rather than silently changing the result.

This is a fresh held-out run because these questions and documents were not used for earlier tuning. Its retrieval task is still easy: each new document fits into one chunk, and there are only six answerable held-out questions. The results do not establish performance on longer, multi-chunk sources or a larger unseen set. The provider adapter did not return billed token counts, so this report does not claim a token or cost measurement.
