from abc import ABC, abstractmethod

from app.entities import ParsedDocument


class DocumentParser(ABC):
    @abstractmethod
    def parse(self, filename: str, data: bytes) -> ParsedDocument:
        """Extract pages in source order, preserving their original page numbers."""
