from abc import ABC, abstractmethod
from departmentoftransporttask.model import Chunk

class VectorDB(ABC):

    @abstractmethod
    def add_documents(self, chunks: list[Chunk]) -> None:
        pass

    @abstractmethod
    def similarity_search(self, query: str, top_k: int = 10) -> list[dict]:
        pass

    @abstractmethod
    def get_document_metadata(
        self, source: str
    ) -> dict[str, str | None] | None:
        """Retrieve metadata for an existing document."""
        pass

    @abstractmethod
    def delete_document(self, source: str) -> None:
        """Delete all chunks belonging to a document."""
        pass