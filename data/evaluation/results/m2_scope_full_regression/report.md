# M2 source-scope regression

The original `../m2_v2/` run found the required downtime evidence at rank 1, but the context also included an E2072-specific passage at rank 3. The model combined both and presented the E2072 follow-up work-order rule as general downtime policy. Citation validation confirmed that `[S3]` existed; it could not establish that the claim stayed within the source's scope.

Adding the filename and stronger scope instructions alone did not fix two live retries (see `../m2_scope_regression/answers_prompt_1.json` and `../m2_scope_regression/answers_prompt_2.json`). The context builder now conservatively excludes a source whose filename contains a specific fault code when the question does not name that code. It still admits that source for a question naming the code. Two live one-question retries cited only the general downtime document (`../m2_scope_regression/answers_guard_1.json` and `../m2_scope_regression/answers_guard_2.json`).

The complete 20-question chat regression reused dataset version 2 and its locked 200-token, 30-overlap configuration. It made fresh model calls but did not retune retrieval. Manual passage review in `reviews.json` found:

| Regression measure | Result |
|---|---:|
| Previously failing downtime answer | Correct; cites `downtime.md` only |
| Development answer correctness | 11/11 |
| Development abstention | 1/1 |
| Formerly held-out answer correctness | 6/6 |
| Formerly held-out abstention | 2/2 |
| Formerly held-out claim support | 6/6 |
| Formerly held-out citation references | 6/6 valid |
| Citation rejections | 0/20 |

These are **regression results**, not a fresh held-out score: the downtime question guided the change. The filename rule covers explicit fault codes such as E2072. It cannot infer every document's authority or scope from arbitrary prose, and it may withhold a code-named document when a question describes that fault without its code. A later design should store authoritative scope metadata and evaluate that limitation with new unseen questions.
