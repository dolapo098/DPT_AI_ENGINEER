from abc import ABC, abstractmethod


class IDPTRAGService(ABC):
    @abstractmethod
    def run(self) -> str:
        """Run the Department for Transport RAG application."""
        pass
