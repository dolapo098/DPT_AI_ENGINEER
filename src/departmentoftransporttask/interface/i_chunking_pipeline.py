from abc import ABC, abstractmethod

from departmentoftransporttask.model import Chunk, ProcessedDocument


class IChunkingPipeline(ABC):
    """Interface for document chunking."""

    @abstractmethod
    def create_chunks(self, document: ProcessedDocument) -> list[Chunk]:
        """Split a processed document into chunks."""
        pass

    @property
    @abstractmethod
    def config(self) -> str:
        """Return the current chunking configuration."""
        pass
