"""Run the frozen M2 corpus in a disposable PostgreSQL schema."""

import argparse
import hashlib
import json
import random
import time
from datetime import datetime
from pathlib import Path
from time import perf_counter
from uuid import UUID, uuid4

from sqlalchemy import delete
from sqlalchemy.orm import Session

from app.api.dependencies import get_context_builder
from app.core.config import get_settings
from app.infrastructure.database.connection import Base, engine
from app.infrastructure.database.models import Document, DocumentChunk
from app.infrastructure.llm.provider.openai_provider import OpenAIProvider
from app.infrastructure.repository.postgres_document_repository import PostgresDocumentRepository
from app.service.embedding.service import count_tokens, generate_embeddings, get_embedding_model
from app.service.evaluation.metrics import score_retrieval
from app.service.evaluation.service import summarize_retrieval
from app.service.generation.citation_validator import InvalidCitationError
from app.orch.rag import RAGService
from app.service.ingestion.chunking import chunk_spans
from app.service.ingestion.parser import get_parser
from app.service.ingestion.service import IngestionService
from app.service.retrieval.service import RetrievalService

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/evaluation/dataset.json"
MODES = ("semantic", "keyword", "hybrid")


def write_json(path: Path, value) -> None:
    def convert(item):
        if isinstance(item, (datetime, UUID)):
            return str(item)
        raise TypeError(type(item).__name__)

    path.write_text(json.dumps(value, indent=2, default=convert, ensure_ascii=False) + "\n")


def load_dataset(dataset_path: Path = DATASET) -> dict:
    dataset = json.loads(dataset_path.read_text())
    assert len(dataset["questions"]) >= 20
    for source, expected_hash in dataset["source_sha256"].items():
        path = dataset_path.parent / "sources" / source
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected_hash, source
    for label in dataset["evidence"]:
        content = (dataset_path.parent / "sources" / label["source"]).read_text()
        assert content[label["start_char"] : label["end_char"]] == label["text"]
    return dataset


def rechunk(
    db: Session, documents: dict[str, dict], size: int, overlap: int,
    dataset_path: Path = DATASET,
) -> int:
    ids = [UUID(item["document_id"]) for item in documents.values()]
    db.execute(delete(DocumentChunk).where(DocumentChunk.doc_id.in_(ids)))
    total = 0
    for filename, saved in documents.items():
        data = (dataset_path.parent / "sources" / filename).read_bytes()
        parsed = get_parser(filename).parse(filename, data)
        chunks = []
        metadata = []
        for page in parsed.pages:
            for start, end in chunk_spans(page.text, size, overlap):
                chunks.append(page.text[start:end])
                metadata.append((page.page_number, start, end))
        vectors = generate_embeddings(chunks)
        counts = count_tokens(chunks)
        for index, (chunk, vector, count, meta) in enumerate(
            zip(chunks, vectors, counts, metadata, strict=True)
        ):
            page, start, end = meta
            db.add(
                DocumentChunk(
                    doc_id=UUID(saved["document_id"]),
                    chunk_index=index,
                    content=chunk,
                    embedding=vector,
                    token_count=count,
                    page_number=page,
                    start_char=start,
                    end_char=end,
                )
            )
            total += 1
    db.commit()
    return total


def retrieve_split(
    service: RetrievalService, questions: list[dict], labels: dict,
    split: str, size: int, overlap: int, cutoff: datetime,
) -> list[dict]:
    jobs = [(question, mode) for question in questions if question["split"] == split for mode in MODES]
    random.Random(2027).shuffle(jobs)
    runs = []
    for question, mode in jobs:
        started = perf_counter()
        results = service.retrieve(question["question"], 5, mode=mode, as_of=cutoff)
        elapsed = (perf_counter() - started) * 1000
        runs.append(
            {
                "question_id": question["id"],
                "split": split,
                "mode": mode,
                "chunk_size": size,
                "chunk_overlap": overlap,
                "elapsed_ms": round(elapsed, 2),
                "score": score_retrieval(question["evidence_ids"], labels, results)
                if question["evidence_ids"] else None,
                "results": results,
            }
        )
    return runs


def metric_key(runs: list[dict]) -> tuple[float, float, float]:
    hybrid = summarize_retrieval([run for run in runs if run["mode"] == "hybrid"])
    return (
        hybrid["recall_at_5"] or 0,
        hybrid["mrr_at_5"] or 0,
        -(hybrid["median_latency_ms"] or float("inf")),
    )


def evaluate_chat(
    service: RAGService, questions: list[dict], labels: dict, cutoff: datetime,
    delay_seconds: float,
) -> list[dict]:
    answers = []
    for index, question in enumerate(questions):
        if index:
            time.sleep(delay_seconds)
        started = perf_counter()
        row = {
            "question_id": question["id"],
            "split": question["split"],
            "question": question["question"],
            "expected_facts": question["expected_facts"],
            "expected_abstention": question["abstain"],
        }
        try:
            response = service.ask(question["question"], top_k=5, mode="hybrid", as_of=cutoff)
            row["response"] = response
            row["abstained"] = response["answer"].strip() == "The supplied documents do not answer this question."
            row["references"] = [
                {
                    "source_id": source["source_id"],
                    "valid": bool(source.get("document_id"))
                    and source.get("chunk_id") is not None,
                    "evidence_ids": [
                        label_id for label_id, label in labels.items()
                        if source["document_id"] == label["document_id"]
                        and source["page_number"] == label["page_number"]
                        and source["start_char"] is not None
                        and source["start_char"] < label["end_char"]
                        and source["end_char"] > label["start_char"]
                    ],
                }
                for source in response["sources"]
            ]
        except InvalidCitationError as exc:
            row["error"] = {"type": type(exc).__name__, "message": str(exc)}
            row["raw_answer"] = exc.raw_answer
            row["source_map"] = exc.source_map
        except Exception as exc:
            row["error"] = {"type": type(exc).__name__, "message": str(exc)}
        row["elapsed_ms"] = round((perf_counter() - started) * 1000, 2)
        answers.append(row)
        print(f"chat {index + 1}/{len(questions)} {question['id']}: "
              f"{'error' if 'error' in row else 'ok'}", flush=True)
    return answers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data/evaluation/results/m2")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--chat-only", action="store_true")
    parser.add_argument("--delay-seconds", type=float, default=6.1)
    parser.add_argument("--question-id", action="append", default=[])
    args = parser.parse_args()
    if args.retrieval_only and args.chat_only:
        parser.error("Choose only one of --retrieval-only and --chat-only")
    if args.question_id and not args.chat_only:
        parser.error("--question-id is only for --chat-only diagnostics")
    if args.chat_only and (args.output / "answers.json").exists():
        parser.error("Chat results already exist; choose a fresh --output directory")
    if not args.chat_only and (args.output / "config.json").exists():
        parser.error("Retrieval results already exist; choose a fresh --output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    dataset_path = args.dataset.resolve()
    dataset = load_dataset(dataset_path)
    if args.question_id:
        selected = set(args.question_id)
        unknown = selected - {question["id"] for question in dataset["questions"]}
        if unknown:
            parser.error(f"Unknown question IDs: {', '.join(sorted(unknown))}")
        dataset["questions"] = [
            question for question in dataset["questions"] if question["id"] in selected
        ]
    cutoff = datetime.fromisoformat(dataset["as_of"])
    get_embedding_model()
    schema = "m2_eval_" + uuid4().hex

    with engine.connect() as connection:
        connection.exec_driver_sql(f"CREATE SCHEMA {schema}")
        connection.exec_driver_sql(f"SET LOCAL search_path TO {schema}, public")
        Base.metadata.create_all(connection, checkfirst=False)
        with Session(connection, join_transaction_mode="create_savepoint") as db:
            repository = PostgresDocumentRepository(db)
            if args.chat_only:
                config = json.loads((args.output / "config.json").read_text())
                assert config["dataset_sha256"] == hashlib.sha256(dataset_path.read_bytes()).hexdigest()
                labels = json.loads((args.output / "labels.json").read_text())
                documents = {}
                for label in labels.values():
                    filename = label["source"]
                    if filename in documents:
                        continue
                    documents[filename] = label
                    db.add(Document(
                        id=UUID(label["document_id"]),
                        logical_document_id=UUID(label["logical_document_id"]),
                        version=label["version"],
                        filename=filename,
                        effective_from=datetime.fromisoformat("2027-01-01T00:00:00+00:00"),
                    ))
                db.commit()
                rechunk(db, documents, config["chosen_chunk_size"], config["chosen_overlap"], dataset_path)
                retrieval = RetrievalService(repository)
                rag = RAGService(retrieval, OpenAIProvider.from_settings(), get_context_builder())
                answers = evaluate_chat(rag, dataset["questions"], labels, cutoff, args.delay_seconds)
                write_json(args.output / "answers.json", answers)
                print(f"Saved {len(answers)} chat responses to {args.output}", flush=True)
                return
            ingestion = IngestionService(repository)
            documents = {
                filename: ingestion.ingest_document(
                    filename, (dataset_path.parent / "sources" / filename).read_bytes()
                )
                for filename in dataset["sources"]
            }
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
            retrieval = RetrievalService(repository)
            runs = []
            for size in (128, 200):
                count = rechunk(db, documents, size, 30, dataset_path)
                part = retrieve_split(retrieval, dataset["questions"], labels, "development", size, 30, cutoff)
                runs.extend(part)
                print(f"development {size}/30: {count} chunks, hybrid {summarize_retrieval([r for r in part if r['mode'] == 'hybrid'])}", flush=True)
            first = [run for run in runs if run["chunk_size"] == 128]
            second = [run for run in runs if run["chunk_size"] == 200]
            winning_size = 128 if metric_key(first) >= metric_key(second) else 200
            count = rechunk(db, documents, winning_size, 0, dataset_path)
            no_overlap = retrieve_split(retrieval, dataset["questions"], labels, "development", winning_size, 0, cutoff)
            runs.extend(no_overlap)
            overlap_runs = [r for r in runs if r["chunk_size"] == winning_size and r["chunk_overlap"] == 30]
            winning_overlap = 0 if metric_key(no_overlap) > metric_key(overlap_runs) else 30
            if winning_overlap == 30:
                count = rechunk(db, documents, winning_size, 30, dataset_path)
            held = retrieve_split(retrieval, dataset["questions"], labels, "held_out", winning_size, winning_overlap, cutoff)
            runs.extend(held)
            write_json(args.output / "retrieval.json", runs)
            config = {
                "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
                "cutoff": cutoff.isoformat(),
                "embedding_model": get_settings().embedding_model,
                "llm_model": get_settings().llm_model,
                "top_k": 5,
                "chosen_chunk_size": winning_size,
                "chosen_overlap": winning_overlap,
                "chunk_count": count,
                "development_comparisons": {
                    f"{size}/{overlap}": summarize_retrieval(
                        [r for r in runs if r["split"] == "development"
                         and r["mode"] == "hybrid"
                         and r["chunk_size"] == size
                         and r["chunk_overlap"] == overlap]
                    )
                    for size, overlap in ((128, 30), (200, 30), (winning_size, 0))
                },
                "held_out": {
                    mode: summarize_retrieval([r for r in held if r["mode"] == mode])
                    for mode in MODES
                },
            }
            write_json(args.output / "config.json", config)
            if not args.retrieval_only:
                rag = RAGService(retrieval, OpenAIProvider.from_settings(), get_context_builder())
                answers = evaluate_chat(rag, dataset["questions"], labels, cutoff, args.delay_seconds)
                write_json(args.output / "answers.json", answers)
            print(f"Saved evaluation artifacts to {args.output}", flush=True)
        connection.rollback()  # Removes the disposable schema and every evaluation row.


if __name__ == "__main__":
    main()
