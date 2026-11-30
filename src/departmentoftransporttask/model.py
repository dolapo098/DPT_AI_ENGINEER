from dataclasses import dataclass
from datetime import date, datetime

from pydantic import BaseModel


class DocumentMetaData(BaseModel):
    title: str
    source: str
    last_updated: datetime
    retrieved: date
    licence: str
    content_hash: str
    chunking_config: str


class Document(BaseModel):
    document_metadata: DocumentMetaData
    content: str


class DocumentElement(BaseModel):
    type: str
    text: str


class ProcessedDocument(BaseModel):
    document_metadata: DocumentMetaData
    elements: list[DocumentElement]


class Chunk(BaseModel):
    chunk_id: str
    content: str
    metadata: DocumentMetaData


@dataclass
class LLMResponse:
    """Wraps an LLM call result."""

    parsed: str


class LLMError(RuntimeError):
    """Raised when the language model cannot produce an answer."""
