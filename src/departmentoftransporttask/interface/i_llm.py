from abc import ABC, abstractmethod

from departmentoftransporttask.model import LLMResponse


class ILLM(ABC):
    """Abstract interface for LLM providers."""

    @abstractmethod
    def invoke(self, prompt: str) -> LLMResponse:
        pass
