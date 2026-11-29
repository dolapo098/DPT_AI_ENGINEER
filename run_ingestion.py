import logging
from dotenv import load_dotenv
from departmentoftransporttask.ingestion import IngestionPipeline
from departmentoftransporttask.database.chroma_db_adapter import ChromaAdapter
from departmentoftransporttask.chunking_pipeline import ChunkingPipeline

load_dotenv()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    vector_db = ChromaAdapter(
        collection_name="dpt_documents"
    )

    chunking_pipeline = ChunkingPipeline()

    ingestion_pipeline = IngestionPipeline(
        documents_directory="data/govuk_motoring_docs",
        vector_db=vector_db,
        chunking_pipeline=chunking_pipeline,
    )

    ingestion_pipeline.load_documents()


if __name__ == "__main__":
    main()
