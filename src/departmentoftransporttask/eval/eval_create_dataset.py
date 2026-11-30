import logging
import time
from pathlib import Path

import pandas as pd

from departmentoftransporttask.interface.i_eval_create_dataset import (
    IEvalCreateDataSet,
)
from departmentoftransporttask.interface.i_llm import ILLM
from departmentoftransporttask.interface.i_ragas_evaluator import IRagasEvaluator
from departmentoftransporttask.interface.i_retriever import IRetriever
from departmentoftransporttask.prompt import (
    DPT_SYSTEM_PROMPT,
    rag_question_answering_prompt,
)

logger = logging.getLogger(__name__)


class EvalCreateDataSet(IEvalCreateDataSet):
    """Creates and evaluates an enriched dataset using the existing RAG components."""

    FIELDNAMES = [
        "question",
        "expected_answer",
        "retrieved_context",
        "generated_answer",
        "faithfulness",
        "answer_relevancy",
        "answer_correctness",
        "context_precision",
        "context_recall",
    ]

    METRIC_FIELDNAMES = [
        "faithfulness",
        "answer_relevancy",
        "answer_correctness",
        "context_precision",
        "context_recall",
    ]

    def __init__(
        self,
        evaluation_dataset_path: str | Path,
        output_dataset_path: str | Path,
        retriever: IRetriever,
        llm: ILLM,
        ragas_evaluator: IRagasEvaluator,
        batch_size: int = 10,
        batch_delay_seconds: int = 60,
    ):
        self.evaluation_dataset_path = Path(evaluation_dataset_path)
        self.output_dataset_path = Path(output_dataset_path)

        self.retriever = retriever
        self.llm = llm
        self.ragas_evaluator = ragas_evaluator

        self.batch_size = batch_size
        self.batch_delay_seconds = batch_delay_seconds

    def run(self) -> None:
        """Generate, evaluate and save the dataset in batches."""

        logger.info("Starting enriched evaluation dataset generation.")

        if self.batch_size <= 0:
            raise ValueError("Batch size must be greater than zero.")

        # 1. Load the original evaluation dataset.
        evaluation_df = self._load_evaluation_dataset()

        # 2. Remove questions that have already been successfully saved.
        evaluation_df = self._drop_already_done(evaluation_df)

        total_questions = len(evaluation_df)

        if total_questions == 0:
            logger.info("All evaluation questions have already been processed.")
            return

        total_batches = (total_questions + self.batch_size - 1) // self.batch_size

        # 3. Determine whether to create or append to the output CSV.
        first_batch = not self.output_dataset_path.exists() or self.output_dataset_path.stat().st_size == 0

        # 4. Process the remaining questions in batches.
        for batch_index, start in enumerate(
            range(0, total_questions, self.batch_size),
            start=1,
        ):
            batch_df = evaluation_df.iloc[start : start + self.batch_size]

            logger.info(
                "Processing batch %d of %d (%d questions).",
                batch_index,
                total_batches,
                len(batch_df),
            )

            enriched_rows = []

            # 5. Retrieve context and generate answers.
            for index, (_, row) in enumerate(
                batch_df.iterrows(),
                start=start + 1,
            ):
                question = row["question"]
                expected_answer = row["answer"]

                logger.info(
                    "Processing question %d of %d.",
                    index,
                    total_questions,
                )

                enriched_rows.append(
                    self._process_question(
                        question,
                        expected_answer,
                    )
                )

            enriched_df = pd.DataFrame(enriched_rows)

            # 6. Evaluate the generated answers using Ragas.
            evaluated_df = self.ragas_evaluator.evaluate_batch(enriched_df)

            # 7. Ensure the expected output column order.
            evaluated_df = evaluated_df[self.FIELDNAMES]

            # 8. Save only questions with all five evaluation scores.
            # Questions with missing scores will be retried on the next run.
            complete_df = evaluated_df.dropna(subset=self.METRIC_FIELDNAMES)

            failed = len(evaluated_df) - len(complete_df)

            if failed:
                logger.warning(
                    "%d questions had missing evaluation scores "
                    "and were not saved. They can be retried on the next run.",
                    failed,
                )

            # 9. Save successfully evaluated questions.
            if not complete_df.empty:
                self._append_enriched_dataset(
                    complete_df,
                    first_batch=first_batch,
                )

                first_batch = False

            logger.info(
                "Completed batch %d of %d. Saved %d evaluated questions.",
                batch_index,
                total_batches,
                len(complete_df),
            )

            # 10. Wait before processing the next batch.
            if batch_index < total_batches:
                logger.info(
                    "Waiting %d seconds before the next batch.",
                    self.batch_delay_seconds,
                )

                time.sleep(self.batch_delay_seconds)

        logger.info(
            "Enriched evaluation dataset saved to %s.",
            self.output_dataset_path,
        )

    def _load_evaluation_dataset(self) -> pd.DataFrame:
        """Load the original evaluation questions and expected answers."""

        if not self.evaluation_dataset_path.exists():
            raise FileNotFoundError(f"Evaluation dataset not found: {self.evaluation_dataset_path}")

        df = pd.read_csv(
            self.evaluation_dataset_path,
            encoding="utf-8-sig",
        )

        required_columns = {"question", "answer"}

        if not required_columns.issubset(df.columns):
            raise ValueError("Evaluation CSV must contain 'question' and 'answer' columns.")

        logger.info(
            "Loaded %d evaluation questions.",
            len(df),
        )

        return df

    def _drop_already_done(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Skip questions already saved in the output CSV."""

        if not self.output_dataset_path.exists():
            return df

        if self.output_dataset_path.stat().st_size == 0:
            return df

        saved_df = pd.read_csv(
            self.output_dataset_path,
            encoding="utf-8",
        )

        if "question" not in saved_df.columns:
            raise ValueError("Existing output CSV does not contain a question column.")

        completed_questions = set(saved_df["question"].dropna())

        remaining_df = df[~df["question"].isin(completed_questions)].copy()

        logger.info(
            "Skipping %d completed questions. %d questions remaining.",
            len(df) - len(remaining_df),
            len(remaining_df),
        )

        return remaining_df

    def _process_question(
        self,
        question: str,
        expected_answer: str,
    ) -> dict:
        """Retrieve context and generate an answer for one question."""

        # Retrieve relevant document chunks.
        relevant_chunks = self.retriever.retrieve(question)

        # Format retrieved context for storage.
        retrieved_context = self._format_retrieved_context(relevant_chunks)

        # Build the RAG prompt.
        prompt = rag_question_answering_prompt(
            system_prompt=DPT_SYSTEM_PROMPT,
            question=question,
            chunks=relevant_chunks,
        )

        # Generate the answer.
        response = self.llm.invoke(prompt)

        generated_answer = response.parsed

        return {
            "question": question,
            "expected_answer": expected_answer,
            "retrieved_context": retrieved_context,
            "generated_answer": generated_answer,
        }

    def _format_retrieved_context(
        self,
        chunks: list,
    ) -> str:
        """Convert retrieved chunks into text stored in the CSV."""

        formatted_chunks = []

        for chunk in chunks:
            content = (
                getattr(chunk, "content", None)
                or getattr(chunk, "text", None)
                or getattr(chunk, "page_content", None)
                or str(chunk)
            )

            metadata = getattr(chunk, "metadata", None)

            if metadata:
                formatted_chunks.append(f"Content: {content}\nMetadata: {metadata}")
            else:
                formatted_chunks.append(str(content))

        return "\n\n--- Retrieved Chunk ---\n\n".join(formatted_chunks)

    def _append_enriched_dataset(
        self,
        batch_df: pd.DataFrame,
        first_batch: bool,
    ) -> None:
        """Create or append to the enriched evaluation CSV."""

        if batch_df.empty:
            return

        self.output_dataset_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        batch_df.to_csv(
            self.output_dataset_path,
            mode="w" if first_batch else "a",
            header=first_batch,
            index=False,
            encoding="utf-8",
        )

        logger.info(
            "Saved %d rows to %s.",
            len(batch_df),
            self.output_dataset_path,
        )
