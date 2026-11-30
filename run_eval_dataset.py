import logging

from departmentoftransporttask.database.chroma_db_adapter import ChromaAdapter
from departmentoftransporttask.eval.eval_create_dataset import EvalCreateDataSet
from departmentoftransporttask.eval.ragas_evaluator import RagasEvaluator
from departmentoftransporttask.interface.i_eval_create_dataset import (
    IEvalCreateDataSet,
)
from departmentoftransporttask.interface.i_retriever import IRetriever
from departmentoftransporttask.llm import GroqLLM
from departmentoftransporttask.retriever import Retriever


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # Initialise the vector database.
    vector_db = ChromaAdapter(collection_name="dpt_documents")

    # Initialise the RAG components.
    retriever: IRetriever = Retriever(vector_db)
    llm = GroqLLM()

    # Initialise the Ragas evaluator.
    ragas_evaluator = RagasEvaluator()

    # Create the enriched evaluation dataset.
    eval_dataset: IEvalCreateDataSet = EvalCreateDataSet(
        evaluation_dataset_path="data/eval_file.csv",
        output_dataset_path="data/enriched_eval_file.csv",
        retriever=retriever,
        llm=llm,
        ragas_evaluator=ragas_evaluator,
        batch_size=10,
        batch_delay_seconds=60,
    )

    eval_dataset.run()


if __name__ == "__main__":
    main()
