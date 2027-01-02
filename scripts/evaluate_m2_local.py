"""Seed a fresh synthetic corpus in local PostgreSQL and evaluate it there."""

import argparse
import hashlib
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.dependencies import get_context_builder
from app.core.config import get_settings
from app.infrastructure.database.connection import engine
from app.infrastructure.database.models import Document, DocumentChunk
from app.infrastructure.llm.provider.openai_provider import OpenAIProvider
from app.infrastructure.repository.postgres_document_repository import PostgresDocumentRepository
from app.orch.rag import RAGService
from app.service.embedding.service import get_embedding_model
from app.service.evaluation.service import summarize_retrieval
from app.service.ingestion.service import IngestionService
from app.service.retrieval.service import RetrievalService
from scripts.evaluate_m2 import evaluate_chat, load_dataset, retrieve_split, write_json

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/evaluation/dataset_v3.json"
OUTPUT = ROOT / "data/evaluation/results/m2_local_fresh"


def stored_source_matches(db: Session, doc: Document, source_text: str) -> bool:
    chunks = db.scalars(
        select(DocumentChunk)
        .where(DocumentChunk.doc_id == doc.id)
        .order_by(DocumentChunk.chunk_index)
    ).all()
    return bool(chunks) and all(
        chunk.page_number is None
        and chunk.start_char is not None
        and chunk.end_char is not None
        and chunk.content == source_text[chunk.start_char:chunk.end_char]
        for chunk in chunks
    )


def seed_local_corpus(db: Session, dataset: dict, dataset_path: Path) -> dict:
    """Add only missing named sources; never replace or delete existing rows."""
    repository = PostgresDocumentRepository(db)
    ingestion = IngestionService(repository)
    documents = {}
    for filename in dataset["sources"]:
        source_path = dataset_path.parent / "sources" / filename
        source_text = source_path.read_text()
        existing = db.scalars(select(Document).where(Document.filename == filename)).all()
        if existing:
            matching = [doc for doc in existing if stored_source_matches(db, doc, source_text)]
            if len(existing) != 1 or len(matching) != 1:
                raise ValueError(
                    f"Local document {filename} is ambiguous or differs from the frozen source"
                )
            doc = matching[0]
            documents[filename] = {
                "document_id": str(doc.id),
                "logical_document_id": str(doc.logical_document_id),
                "version": doc.version,
                "added_now": False,
            }
            continue
        saved = ingestion.ingest_document(filename, source_path.read_bytes())
        documents[filename] = {**saved, "added_now": True}
        print(f"seeded {filename}: {saved['document_id']}", flush=True)
    return documents


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--delay-seconds", type=float, default=6.1)
    parser.add_argument("--skip-chat", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output directory already contains results; choose a fresh path")

    dataset_path = args.dataset.resolve()
    dataset = load_dataset(dataset_path)
    if dataset.get("as_of") is not None:
        parser.error("This local run freezes its cutoff after seeding")
    args.output.mkdir(parents=True, exist_ok=True)
    get_embedding_model()

    with Session(engine) as db:
        documents = seed_local_corpus(db, dataset, dataset_path)
        cutoff = datetime.now(UTC)
        for filename, saved in documents.items():
            doc = db.get(Document, UUID(saved["document_id"]))
            if doc is None or not (
                doc.effective_from <= cutoff
                and (doc.effective_to is None or cutoff < doc.effective_to)
            ):
                raise ValueError(f"{filename} is not active at the frozen cutoff")

        labels = {
            label["id"]: {
                **label,
                "document_id": documents[label["source"]]["document_id"],
                "logical_document_id": documents[label["source"]]["logical_document_id"],
                "version": documents[label["source"]]["version"],
            }
            for label in dataset["evidence"]
        }
        write_json(args.output / "labels.json", labels)
        repository = PostgresDocumentRepository(db)
        retrieval = RetrievalService(repository)
        settings = get_settings()
        runs = []
        for split in ("development", "held_out"):
            runs.extend(
                retrieve_split(
                    retrieval, dataset["questions"], labels, split,
                    settings.chunk_size, settings.chunk_overlap, cutoff,
                )
            )
        write_json(args.output / "retrieval.json", runs)
        config = {
            "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
            "database": "existing local PostgreSQL public schema",
            "cutoff": cutoff.isoformat(),
            "embedding_model": settings.embedding_model,
            "llm_model": settings.llm_model,
            "top_k": 5,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "documents": documents,
            "retrieval": {
                split: {
                    mode: summarize_retrieval(
                        [r for r in runs if r["split"] == split and r["mode"] == mode]
                    )
                    for mode in ("semantic", "keyword", "hybrid")
                }
                for split in ("development", "held_out")
            },
        }
        write_json(args.output / "config.json", config)
        print("retrieval complete", flush=True)
        if args.skip_chat:
            return
        rag = RAGService(retrieval, OpenAIProvider.from_settings(), get_context_builder())
        answers = evaluate_chat(
            rag, dataset["questions"], labels, cutoff, args.delay_seconds
        )
        write_json(args.output / "answers.json", answers)
        print(f"saved {len(answers)} chat responses to {args.output}", flush=True)


if __name__ == "__main__":
    main()
