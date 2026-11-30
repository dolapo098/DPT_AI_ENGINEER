from abc import ABC, abstractmethod

from departmentoftransporttask.model import Chunk


class IRetriever(ABC):
    """Contract for retrieving relevant document chunks."""

    @abstractmethod
    def retrieve(self, query: str, top_k: int = 5) -> list[Chunk]:
        """Retrieve relevant chunks for a user query."""
        pass
