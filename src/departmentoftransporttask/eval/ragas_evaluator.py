import logging
import os

import pandas as pd
from datasets import Dataset
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from ragas import evaluate
from ragas.metrics import (
    answer_correctness,
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)
from ragas.run_config import RunConfig

from departmentoftransporttask.interface.i_ragas_evaluator import (
    IRagasEvaluator,
)

load_dotenv()

logger = logging.getLogger(__name__)


class RagasEvaluator(IRagasEvaluator):
    """Scores generated answers with a Groq-hosted judge model."""

    METRICS = [
        "faithfulness",
        "answer_relevancy",
        "answer_correctness",
        "context_precision",
        "context_recall",
    ]

    def __init__(self):
        groq_api_key = os.getenv("GROQ_API_KEY")
        groq_model = os.getenv("GROQ_MODEL")
        groq_temperature = os.getenv("GROQ_TEMPERATURE", "0.0")
        embedding_model = os.getenv("SENTENCE_TRANSFORMER_MODEL")

        if not groq_api_key:
            raise ValueError("GROQ_API_KEY must be configured.")

        if not groq_model:
            raise ValueError("GROQ_MODEL must be configured.")

        if not embedding_model:
            raise ValueError("SENTENCE_TRANSFORMER_MODEL must be configured.")

        self.llm = ChatGroq(
            groq_api_key=groq_api_key,
            model=groq_model,
            temperature=float(groq_temperature),
        )

        self.embeddings = HuggingFaceEmbeddings(model_name=embedding_model)

        # Groq supports one generation per request.
        answer_relevancy.strictness = 1

        logger.info("Initialised Ragas evaluator using model: %s", groq_model)
        logger.info("Using embedding model: %s", embedding_model)

    def evaluate_batch(self, batch_df: pd.DataFrame) -> pd.DataFrame:
        """Score one batch and return it with the metric columns added."""

        data_samples = {
            "question": batch_df["question"].tolist(),
            "answer": batch_df["generated_answer"].tolist(),
            "contexts": batch_df["retrieved_context"].apply(self._extract_contexts).tolist(),
            "ground_truth": batch_df["expected_answer"].tolist(),
        }

        dataset = Dataset.from_dict(data_samples)

        logger.info("Evaluating batch of %d questions", len(batch_df))

        scores = evaluate(
            dataset,
            metrics=[
                faithfulness,
                answer_relevancy,
                answer_correctness,
                context_precision,
                context_recall,
            ],
            llm=self.llm,
            embeddings=self.embeddings,
            run_config=RunConfig(
                max_workers=1,
                timeout=180,
                max_retries=3,
            ),
            raise_exceptions=False,
        )

        scores_df = scores.to_pandas()

        missing_metrics = [metric for metric in self.METRICS if metric not in scores_df.columns]

        if missing_metrics:
            raise ValueError(f"Ragas did not return these metrics: {missing_metrics}")

        scores_df = scores_df[self.METRICS]

        evaluated_df = pd.concat(
            [
                batch_df.reset_index(drop=True),
                scores_df.reset_index(drop=True),
            ],
            axis=1,
        )

        nan_counts = evaluated_df[self.METRICS].isna().sum()
        failed_metrics = nan_counts[nan_counts > 0].to_dict()

        if failed_metrics:
            logger.warning(
                "Missing scores per metric: %s",
                failed_metrics,
            )
        else:
            logger.info("All Ragas evaluation scores were generated successfully.")

        logger.info("Completed evaluation of batch")

        return evaluated_df

    @staticmethod
    def _extract_contexts(retrieved_context: str) -> list[str]:
        """Turn the stored context string back into a list of chunk texts."""

        if not isinstance(retrieved_context, str) or not retrieved_context.strip():
            return []

        chunks = retrieved_context.split("\n\n--- Retrieved Chunk ---\n\n")

        return [
            chunk.split("\nMetadata:", 1)[0].removeprefix("Content:").strip() for chunk in chunks if chunk.strip()
        ]
