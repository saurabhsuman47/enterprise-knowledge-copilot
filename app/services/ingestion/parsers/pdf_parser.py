from threading import Lock

import pymupdf

from app.entities import ParsedDocument, ParsedPage
from app.services.ingestion.parsers.document_parser import DocumentParser

# Uploads run in worker threads. Serialize access to PyMuPDF within this process.
_pdf_lock = Lock()
_PDF_ERRORS = (RuntimeError, pymupdf.mupdf.FzErrorBase)


class PDFParser(DocumentParser):
    def parse(self, filename: str, data: bytes) -> ParsedDocument:
        pages = []
        try:
            with _pdf_lock, pymupdf.open(stream=data, filetype="pdf") as pdf:
                if not pdf.is_pdf:
                    raise ValueError("Invalid PDF document")
                if pdf.needs_pass:
                    raise ValueError("Password-protected PDFs are not supported")

                for index in range(pdf.page_count):
                    try:
                        text = pdf[index].get_text("text")
                    except (*_PDF_ERRORS, ValueError, IndexError) as exc:
                        raise ValueError(
                            f"Unable to read PDF page {index + 1}"
                        ) from exc

                    if text.strip():
                        pages.append(ParsedPage(text=text, page_number=index + 1))
        except _PDF_ERRORS as exc:
            raise ValueError("Invalid or unreadable PDF document") from exc

        if not pages:
            raise ValueError("PDF has no extractable text")
        return ParsedDocument(filename=filename, pages=pages)
