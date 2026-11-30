from abc import ABC, abstractmethod

import pandas as pd


class IRagasEvaluator(ABC):
    @abstractmethod
    def evaluate_batch(self, batch_df: pd.DataFrame) -> pd.DataFrame:
        """Evaluate a batch and return it with evaluation scores."""
        pass
