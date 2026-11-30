import logging
import os

from departmentoftransporttask.database.vector_db import VectorDB
from departmentoftransporttask.interface.i_retriever import IRetriever
from departmentoftransporttask.model import Chunk

logger = logging.getLogger(__name__)


class Retriever(IRetriever):
    """Retrieves relevant chunks using vector similarity search."""

    def __init__(self, vector_db: VectorDB):
        self.vector_db = vector_db

        threshold = os.getenv("RELEVANCE_THRESHOLD")

        if threshold is None:
            raise ValueError("RELEVANCE_THRESHOLD must be configured.")

        self.relevance_threshold = float(threshold)

        if self.relevance_threshold < 0:
            raise ValueError("RELEVANCE_THRESHOLD must be non-negative.")

    def retrieve(self, query: str, top_k: int = 5) -> list[Chunk]:
        """Search for similar chunks and filter by relevance."""

        logger.info("Starting similarity search")

        results = self.vector_db.similarity_search(
            query=query,
            top_k=top_k,
        )

        logger.info("Retrieved %d chunks from vector database", len(results))

        relevant_chunks = [
            Chunk(
                chunk_id=result["chunk_id"],
                content=result["content"],
                metadata=result["metadata"],
            )
            for result in results
            if result["distance"] <= self.relevance_threshold
        ]

        logger.info(
            "Retained %d of %d chunks after relevance filtering",
            len(relevant_chunks),
            len(results),
        )

        return relevant_chunks
