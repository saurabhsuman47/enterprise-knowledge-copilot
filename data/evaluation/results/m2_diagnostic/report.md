# M2 citation diagnostic

The frozen M2 baseline remains in `../m2/`. This diagnostic reused six questions that the first run rejected: three development and three formerly held-out. These questions are now regression examples, not an unseen held-out set.

| Run | Prompt and validator | Accepted |
|---|---|---:|
| `answers.json` | Original | 0/6 |
| `answers_after.json` | Short, separately cited sentences; accept `【S1】` as `[S1]` | 4/6 |
| `answers_final_two.json` | Also require one sentence for a single-part question; reran the two remaining failures | 2/2 |

The original six drafts and the passages supplied to the model are saved in `answers.json`. Five placed a citation after multiple factual sentences or list items. One used `【S1】` rather than the bracket form accepted by the validator. The E2072 work-order answer also included many related details beyond the three facts the question needed; the source supported most of those details, but the citation placement failed validation.

The validator still rejects uncited factual sentences and unknown source IDs. The last two diagnostic answers are concise, cited and supported by their supplied passages. Since provider output varies between runs and the final prompt was only rerun on two questions, these counts are not a new M2 answer-correctness score. A future unbiased score needs fresh unseen questions and a full reviewed run.
