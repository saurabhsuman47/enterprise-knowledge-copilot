# Enterprise Knowledge Copilot

## Chat with Groq

The chat API uses the existing OpenAI-compatible provider. The local `.env`
already has the Groq model and endpoint settings. Create a key at
[Groq Console](https://console.groq.com/keys), add `LLM_API_KEY=your-key` to
`.env`, and restart FastAPI. Then try `POST /api/v1/chat` in Swagger at
`http://127.0.0.1:8000/docs`. For a fresh checkout, copy the settings from
[`.env.example`](.env.example) into `.env` alongside `DATABASE_URL`.

The example uses Groq's `openai/gpt-oss-20b` model. The free plan has rate
limits; check your current limits in the Groq Console. Use synthetic documents
for evaluation unless your organization has approved sending document passages
to Groq.

## M2 evaluation

For a fresh database, run `docker compose up -d` and
`uv run python -m scripts.init_db`. When upgrading an M1 database, apply
`migrations/001_add_document_metadata.sql` and then
`migrations/002_add_full_text_search.sql` before running the evaluation.

```bash
HF_HUB_OFFLINE=1 uv run python -m scripts.evaluate_m2 --retrieval-only --output data/evaluation/results/m2_replay
HF_HUB_OFFLINE=1 uv run python -m scripts.evaluate_m2 --chat-only --output data/evaluation/results/m2_replay
```

The live chat run uses the Groq key in `.env`. Both commands use a disposable
PostgreSQL schema. The frozen questions and labels are in
[`data/evaluation/dataset.json`](data/evaluation/dataset.json); the scores and
failures are in the [M2 report](data/evaluation/results/m2/report.md).
For a new run, review the returned answers against their cited passages before
creating its `reviews.json` and generating a new report.

In the first held-out run, hybrid retrieval covered all six answerable cases,
but only three of six chat answers met the required facts. Three chat responses
were rejected for missing or incomplete citations. These are M2 baseline
results, not acceptance of the answer quality target.

To reproduce an API request against documents uploaded to the application
database, open Swagger and submit `POST /api/v1/chat` with:

```json
{"question": "Who should I call for E1045?", "top_k": 5, "mode": "hybrid"}
```
