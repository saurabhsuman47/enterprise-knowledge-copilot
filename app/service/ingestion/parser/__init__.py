from pathlib import Path

from app.service.ingestion.parser.document_parser import DocumentParser


def get_parser(filename: str) -> DocumentParser:
    match Path(filename).suffix.lower():
        case ".pdf":
            from app.service.ingestion.parser.pdf_parser import PDFParser

            return PDFParser()
        case ".txt" | ".md":
            from app.service.ingestion.parser.text_parser import TextParser

            return TextParser()
        case _:
            raise ValueError("Only PDF, TXT and MD files are supported")
