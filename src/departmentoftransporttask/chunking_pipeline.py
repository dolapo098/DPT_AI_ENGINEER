import os
from uuid import uuid4
from langchain_text_splitters import RecursiveCharacterTextSplitter
from departmentoftransporttask.model import Chunk, ProcessedDocument
from .interface.i_chunking_pipeline import IChunkingPipeline


class ChunkingPipeline(IChunkingPipeline):
    """Chunk documents using configurable recursive character splitting."""

    def __init__(self):
        self.chunk_size = int(os.getenv("CHUNK_SIZE"))
        self.chunk_overlap = int(os.getenv("CHUNK_OVERLAP"))

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    @property
    def config(self) -> str:
        """Return the current chunking configuration."""
        return f"{self.chunk_size}:{self.chunk_overlap}"

    def create_chunks(self, document: ProcessedDocument) -> list[Chunk]:
        content = "\n\n".join(
            stripped
            for element in document.elements
            if (stripped := element.text.strip())
        )

        document_chunks = self.text_splitter.split_text(content)

        return [
            Chunk(
                chunk_id=str(uuid4()),
                content=content_chunk,
                metadata=document.document_metadata,
            )
            for content_chunk in document_chunks
        ]