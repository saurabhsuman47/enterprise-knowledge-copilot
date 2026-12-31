# Development retrieval comparison

Fixed cutoff `2026-12-31T10:59:44.171637+00:00`. Top-k 5; RRF k=60; 20 candidates per list in hybrid mode.

Corpus: 9 documents and 76 chunks. The original 4 documents / 71 chunks were copied; five synthetic maintenance sources were added only to an isolated schema. The application database is unchanged.

Ten development queries comprise the five M2 examples and five paraphrases. All five intent groups are reserved for development. No held-out dataset existed locally; none was created or scored.

Warm model and one untimed search per mode. perf_counter covers RetrievalService only, including query embedding, SQL, fusion and result serialization. Three randomized repetitions. Excludes HTTP, ingestion and model loading.

| Mode | Hits@5 | MRR@5 | Median elapsed ms |
|---|---:|---:|---:|
| semantic | 30/30 | 1.000 | 8.73 |
| keyword | 12/30 | 0.400 | 1.12 |
| hybrid | 30/30 | 1.000 | 9.78 |

Hit counts include three repeats of ten questions, not thirty independent questions. Labels identify one expected evidence chunk per question. Null rank is a miss within top five. This synthetic development comparison does not measure held-out quality or establish a production default.

| Query | Expected source | Mode | Ranks across three runs | Elapsed ms across three runs |
|---|---|---|---|---|
| How can we reduce machine downtime? | downtime.md | semantic | 1, 1, 1 | 9.03, 7.27, 7.71 |
| How can we reduce machine downtime? | downtime.md | keyword | 1, 1, 1 | 1.07, 1.15, 1.08 |
| How can we reduce machine downtime? | downtime.md | hybrid | 1, 1, 1 | 10.60, 12.02, 8.80 |
| How do we keep production equipment running with fewer stoppages? | downtime.md | semantic | 1, 1, 1 | 8.67, 12.82, 8.42 |
| How do we keep production equipment running with fewer stoppages? | downtime.md | keyword | miss, miss, miss | 3.30, 1.01, 1.16 |
| How do we keep production equipment running with fewer stoppages? | downtime.md | hybrid | 1, 1, 1 | 16.32, 8.75, 9.65 |
| What is MTTR? | mttr.md | semantic | 1, 1, 1 | 12.74, 7.25, 9.50 |
| What is MTTR? | mttr.md | keyword | 1, 1, 1 | 2.96, 1.00, 1.44 |
| What is MTTR? | mttr.md | hybrid | 1, 1, 1 | 9.21, 8.35, 9.55 |
| What does the MTTR maintenance metric measure? | mttr.md | semantic | 1, 1, 1 | 12.18, 7.28, 9.40 |
| What does the MTTR maintenance metric measure? | mttr.md | keyword | miss, miss, miss | 1.12, 1.12, 1.40 |
| What does the MTTR maintenance metric measure? | mttr.md | hybrid | 1, 1, 1 | 9.04, 8.95, 9.36 |
| Find error code E1045 | e1045.md | semantic | 1, 1, 1 | 9.13, 14.02, 8.80 |
| Find error code E1045 | e1045.md | keyword | miss, miss, miss | 2.03, 1.26, 0.98 |
| Find error code E1045 | e1045.md | hybrid | 1, 1, 1 | 10.78, 9.92, 8.53 |
| Who should I call for E1045? | e1045.md | semantic | 1, 1, 1 | 15.67, 8.30, 7.75 |
| Who should I call for E1045? | e1045.md | keyword | miss, miss, miss | 2.00, 0.84, 1.13 |
| Who should I call for E1045? | e1045.md | hybrid | 1, 1, 1 | 16.61, 11.19, 9.34 |
| How does preventive maintenance work? | preventive-maintenance.md | semantic | 1, 1, 1 | 9.06, 8.60, 8.03 |
| How does preventive maintenance work? | preventive-maintenance.md | keyword | 1, 1, 1 | 0.96, 2.38, 1.06 |
| How does preventive maintenance work? | preventive-maintenance.md | hybrid | 1, 1, 1 | 13.37, 10.26, 13.82 |
| How is routine equipment servicing carried out before a failure? | preventive-maintenance.md | semantic | 1, 1, 1 | 12.18, 8.32, 8.64 |
| How is routine equipment servicing carried out before a failure? | preventive-maintenance.md | keyword | miss, miss, miss | 2.47, 1.01, 0.93 |
| How is routine equipment servicing carried out before a failure? | preventive-maintenance.md | hybrid | 1, 1, 1 | 11.31, 9.18, 9.44 |
| Find asset ID P1-ASM-004 | asset-p1-asm-004.md | semantic | 1, 1, 1 | 11.11, 7.53, 7.61 |
| Find asset ID P1-ASM-004 | asset-p1-asm-004.md | keyword | miss, miss, miss | 1.75, 0.99, 0.89 |
| Find asset ID P1-ASM-004 | asset-p1-asm-004.md | hybrid | 1, 1, 1 | 16.46, 8.74, 10.05 |
| Which equipment has identifier P1-ASM-004? | asset-p1-asm-004.md | semantic | 1, 1, 1 | 13.90, 7.46, 10.53 |
| Which equipment has identifier P1-ASM-004? | asset-p1-asm-004.md | keyword | 1, 1, 1 | 1.91, 0.96, 0.97 |
| Which equipment has identifier P1-ASM-004? | asset-p1-asm-004.md | hybrid | 1, 1, 1 | 20.26, 9.27, 10.91 |

Full ranked results, revision IDs, page numbers, offsets and scores are in runs.json. Frozen evidence labels are in labels.json. Corpus text and embeddings are in corpus.json.

Replay the frozen experiment with

```bash
HF_HUB_OFFLINE=1 uv run python -m scripts.compare_retrieval --snapshot data/evaluation/results/development/corpus.json --output data/evaluation/results/replay
```
