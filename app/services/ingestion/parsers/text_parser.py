from app.entities import ParsedDocument, ParsedPage
from app.services.ingestion.parsers.document_parser import DocumentParser


class TextParser(DocumentParser):
    def parse(self, filename: str, data: bytes) -> ParsedDocument:
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("Invalid UTF-8 document") from exc

        if "\x00" in text:
            raise ValueError("Text document contains null characters")
        if not text.strip():
            raise ValueError("Document has no usable content")

        # Keep whitespace and Markdown syntax intact for source offsets.
        return ParsedDocument(filename=filename, pages=[ParsedPage(text=text)])
