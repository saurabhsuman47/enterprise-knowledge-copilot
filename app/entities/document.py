from dataclasses import dataclass
from datetime import datetime
from uuid import UUID


@dataclass
class ParsedPage:
    """Page numbers start at 1. Unpaged sources use None."""

    text: str
    page_number: int | None = None


@dataclass
class ParsedDocument:
    filename: str
    pages: list[ParsedPage]


@dataclass(frozen=True)
class SavedRevision:
    document_id: UUID
    logical_document_id: UUID
    version: int
    effective_from: datetime
