from abc import ABC, abstractmethod


class IEvalCreateDataSet(ABC):
    """Contract for creating an enriched evaluation dataset."""

    @abstractmethod
    def run(self) -> None:
        """Generate and save the enriched evaluation dataset."""
        pass
