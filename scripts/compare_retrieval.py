"""Compare development rankings in an isolated PostgreSQL corpus, then roll it back."""

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter
from uuid import UUID, uuid4

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.infrastructure.database.connection import Base, engine
from app.infrastructure.database.models import Document, DocumentChunk
from app.infrastructure.repository.postgres_document_repository import (
    PostgresDocumentRepository,
)
from app.services.embeddings.service import get_embedding_model
from app.services.ingestion.service import IngestionService
from app.services.retrieval.service import RetrievalService

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/evaluation/development.json"
MODES = ("semantic", "keyword", "hybrid")
TOP_K = 5
REPEATS = 3


def json_default(value):
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, UUID):
        return str(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(type(value).__name__)


def encode(value):
    return json.dumps(value, default=json_default, indent=2, ensure_ascii=False) + "\n"


def corpus(connection):
    return {
        "documents": [
            dict(row)
            for row in connection.execute(select(Document.__table__)).mappings()
        ],
        "chunks": [
            dict(row)
            for row in connection.execute(
                select(
                    *(
                        c
                        for c in DocumentChunk.__table__.columns
                        if c.name != "search_vector"
                    )
                ).order_by(DocumentChunk.id)
            ).mappings()
        ],
    }


def restore(snapshot):
    for row in snapshot["documents"]:
        for key in ("id", "logical_document_id"):
            row[key] = UUID(row[key])
        for key in ("created_at", "effective_from", "effective_to"):
            if row[key] is not None:
                row[key] = datetime.fromisoformat(row[key])
    for row in snapshot["chunks"]:
        row["doc_id"] = UUID(row["doc_id"])
    return snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "data/evaluation/results/development"
    )
    parser.add_argument(
        "--snapshot",
        type=Path,
        help="Replay a saved corpus snapshot instead of reading the live corpus.",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    dataset = json.loads(DATASET.read_text())
    assert dataset["split"] == "development"
    model = get_embedding_model()  # Exclude model loading from retrieval latency.
    labels = []
    for group in dataset["groups"]:
        for index, query in enumerate(group["queries"]):
            labels.append(
                {**group, "query_id": f"{group['id']}-{index + 1}", "query": query}
            )

    with engine.connect() as connection:
        if args.snapshot:
            snapshot = json.loads(args.snapshot.read_text())
            cutoff = datetime.fromisoformat(snapshot["as_of"])
            assert (
                snapshot["dataset_sha256"]
                == hashlib.sha256(DATASET.read_bytes()).hexdigest()
            )
            source = restore(snapshot["corpus"])
        else:
            cutoff = connection.scalar(text("SELECT statement_timestamp()"))
            source = corpus(connection)
            snapshot = {}

        source_document_count = len(source["documents"])
        source_chunk_count = len(source["chunks"])
        schema = "development_retrieval_" + uuid4().hex
        connection.exec_driver_sql(f"CREATE SCHEMA {schema}")
        connection.exec_driver_sql(f"SET LOCAL search_path TO {schema}, public")
        Base.metadata.create_all(connection, checkfirst=False)
        if source["documents"]:
            connection.execute(Document.__table__.insert(), source["documents"])
        if source["chunks"]:
            connection.execute(DocumentChunk.__table__.insert(), source["chunks"])
        connection.exec_driver_sql("""
            SELECT setval(pg_get_serial_sequence('document_chunks', 'id'),
                          COALESCE(max(id), 1), max(id) IS NOT NULL)
            FROM document_chunks
        """)

        with Session(connection, join_transaction_mode="create_savepoint") as db:
            repository = PostgresDocumentRepository(db)
            if not args.snapshot:
                ingestion = IngestionService(repository)
                for group in dataset["groups"]:
                    data = (DATASET.parent / "sources" / group["source"]).read_bytes()
                    assert group["evidence"] in data.decode("utf-8")
                    saved = ingestion.ingest_document(group["source"], data)
                    db.execute(
                        text(
                            "UPDATE documents SET effective_from = :cutoff WHERE id = :id"
                        ),
                        {"cutoff": cutoff, "id": UUID(saved["document_id"])},
                    )
                    db.commit()
                snapshot = {
                    "as_of": cutoff.isoformat(),
                    "dataset_sha256": hashlib.sha256(DATASET.read_bytes()).hexdigest(),
                    "base_documents": source_document_count,
                    "base_chunks": source_chunk_count,
                    "corpus": corpus(connection),
                }

            # Freeze source identity and evidence spans before running any search.
            frozen = snapshot["corpus"]
            documents = {str(row["id"]): row for row in frozen["documents"]}
            for label in labels:
                expected = [
                    row
                    for row in frozen["chunks"]
                    if documents[str(row["doc_id"])]["filename"] == label["source"]
                    and label["evidence"] in row["content"]
                ]
                assert len(expected) == 1, "Expected evidence must resolve uniquely"
                chunk = expected[0]
                doc = documents[str(chunk["doc_id"])]
                label["expected"] = {
                    "chunk_id": chunk["id"],
                    "document_id": str(doc["id"]),
                    "logical_document_id": str(doc["logical_document_id"]),
                    "version": doc["version"],
                    "page_number": chunk["page_number"],
                    "start_char": chunk["start_char"]
                    + chunk["content"].index(label["evidence"]),
                    "end_char": chunk["start_char"]
                    + chunk["content"].index(label["evidence"])
                    + len(label["evidence"]),
                }
            (args.output / "corpus.json").write_text(encode(snapshot))
            (args.output / "labels.json").write_text(encode(labels))

            service = RetrievalService(repository)
            for mode in MODES:
                service.retrieve(labels[0]["query"], TOP_K, mode=mode, as_of=cutoff)
            runs = []
            for repeat in range(1, REPEATS + 1):
                jobs = [(label, mode) for label in labels for mode in MODES]
                random.Random(2026 + repeat).shuffle(jobs)
                for label, mode in jobs:
                    start = perf_counter()
                    results = service.retrieve(
                        label["query"], TOP_K, mode=mode, as_of=cutoff
                    )
                    elapsed_ms = (perf_counter() - start) * 1000
                    rank = next(
                        (
                            i
                            for i, row in enumerate(results, 1)
                            if row["chunk_id"] == label["expected"]["chunk_id"]
                        ),
                        None,
                    )
                    runs.append(
                        {
                            "query_id": label["query_id"],
                            "query": label["query"],
                            "split": "development",
                            "mode": mode,
                            "repeat": repeat,
                            "as_of": cutoff.isoformat(),
                            "top_k": TOP_K,
                            "expected_source": label["source"],
                            "expected_chunk_id": label["expected"]["chunk_id"],
                            "expected_rank": rank,
                            "elapsed_ms": elapsed_ms,
                            "results": results,
                        }
                    )
            environment = {
                "embedding_model": get_settings().embedding_model,
                "model_revision": getattr(
                    model[0].auto_model.config, "_commit_hash", None
                ),
                "device": str(model.device),
                "max_sequence_length": model.max_seq_length,
                "chunk_size": get_settings().chunk_size,
                "chunk_overlap": get_settings().chunk_overlap,
                "postgresql": connection.scalar(text("SELECT version()")),
                "packages": {
                    name: version(name)
                    for name in ("sentence-transformers", "sqlalchemy", "pgvector")
                },
                "timing": "Warm model and one untimed search per mode. perf_counter covers RetrievalService only, including query embedding, SQL, fusion and result serialization. Three randomized repetitions. Excludes HTTP, ingestion and model loading.",
            }
            (args.output / "runs.json").write_text(
                encode({"environment": environment, "runs": runs})
            )
            with (args.output / "runs.csv").open("w", newline="") as stream:
                fields = [key for key in runs[0] if key != "results"]
                writer = csv.DictWriter(
                    stream, fieldnames=fields, extrasaction="ignore"
                )
                writer.writeheader()
                writer.writerows(runs)
            report = [
                "# Development retrieval comparison",
                "",
                f"Fixed cutoff `{cutoff.isoformat()}`. Top-k {TOP_K}; RRF k=60; 20 candidates per list in hybrid mode.",
                "",
                (
                    f"Corpus: {len(frozen['documents'])} documents and {len(frozen['chunks'])} chunks. "
                    f"The original {snapshot['base_documents']} documents / {snapshot['base_chunks']} chunks were copied; "
                    "five synthetic maintenance sources were added only to an isolated schema. The application database is unchanged."
                ),
                "",
                (
                    "Ten development queries comprise the five M2 examples and five paraphrases. "
                    "All five intent groups are reserved for development. No held-out dataset existed locally; none was created or scored."
                ),
                "",
                environment["timing"],
                "",
                "| Mode | Hits@5 | MRR@5 | Median elapsed ms |",
                "|---|---:|---:|---:|",
            ]
            for mode in MODES:
                selected = [run for run in runs if run["mode"] == mode]
                hits = sum(run["expected_rank"] is not None for run in selected)
                mrr = sum(
                    1 / run["expected_rank"] if run["expected_rank"] else 0
                    for run in selected
                ) / len(selected)
                report.append(
                    f"| {mode} | {hits}/{len(selected)} | {mrr:.3f} | {median(r['elapsed_ms'] for r in selected):.2f} |"
                )
            report += [
                "",
                (
                    "Hit counts include three repeats of ten questions, not thirty independent questions. "
                    "Labels identify one expected evidence chunk per question. Null rank is a miss within top five. "
                    "This synthetic development comparison does not measure held-out quality or establish a production default."
                ),
                "",
                "| Query | Expected source | Mode | Ranks across three runs | Elapsed ms across three runs |",
                "|---|---|---|---|---|",
            ]
            grouped = defaultdict(list)
            for run in runs:
                grouped[(run["query_id"], run["mode"])].append(run)
            for label in labels:
                for mode in MODES:
                    selected = sorted(
                        grouped[(label["query_id"], mode)],
                        key=lambda run: run["repeat"],
                    )
                    ranks = ", ".join(
                        str(run["expected_rank"]) if run["expected_rank"] else "miss"
                        for run in selected
                    )
                    times = ", ".join(f"{run['elapsed_ms']:.2f}" for run in selected)
                    report.append(
                        f"| {label['query']} | {label['source']} | {mode} | {ranks} | {times} |"
                    )
            report += [
                "",
                (
                    "Full ranked results, revision IDs, page numbers, offsets and scores are in runs.json. "
                    "Frozen evidence labels are in labels.json. Corpus text and embeddings are in corpus.json."
                ),
                "",
                "Replay the frozen experiment with",
                "",
                "```bash",
                (
                    "HF_HUB_OFFLINE=1 uv run python -m scripts.compare_retrieval "
                    "--snapshot data/evaluation/results/development/corpus.json "
                    "--output data/evaluation/results/replay"
                ),
                "```",
                "",
            ]
            (args.output / "report.md").write_text("\n".join(report))
            print("\n".join(report[:14]))
        connection.rollback()
    print(f"Saved {len(runs)} timed development runs to {args.output}")


if __name__ == "__main__":
    main()
