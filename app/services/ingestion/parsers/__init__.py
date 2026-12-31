from pathlib import Path

from app.services.ingestion.parsers.document_parser import DocumentParser


def get_parser(filename: str) -> DocumentParser:
    match Path(filename).suffix.lower():
        case ".pdf":
            from app.services.ingestion.parsers.pdf_parser import PDFParser

            return PDFParser()
        case ".txt" | ".md":
            from app.services.ingestion.parsers.text_parser import TextParser

            return TextParser()
        case _:
            raise ValueError("Only PDF, TXT and MD files are supported")
