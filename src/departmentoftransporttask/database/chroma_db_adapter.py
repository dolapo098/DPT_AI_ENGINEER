
import logging
import os

import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv

from departmentoftransporttask.model import Chunk
from .vector_db import VectorDB

load_dotenv()

logger = logging.getLogger(__name__)


class ChromaAdapter(VectorDB):
    """ChromaDB implementation of the vector database interface."""

    def __init__(self, collection_name: str):
        chroma_host = os.getenv("CHROMA_HOST")
        chroma_port = os.getenv("CHROMA_PORT")
        embedding_model = os.getenv("SENTENCE_TRANSFORMER_MODEL")

        if not chroma_host or not chroma_port:
            raise ValueError(
                "CHROMA_HOST and CHROMA_PORT must be configured."
            )

        if not embedding_model:
            raise ValueError(
                "SENTENCE_TRANSFORMER_MODEL must be configured."
            )

        self.client = chromadb.HttpClient(
            host=chroma_host,
            port=int(chroma_port),
        )

        self.embedding_function = (
            embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name=embedding_model
            )
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_function,
            metadata={"hnsw:space": "cosine"},
        )

        logger.info(
            "Connected to ChromaDB collection: %s",
            collection_name,
        )

    def add_documents(self, chunks: list[Chunk]) -> None:
        """Add or update document chunks in the collection."""

        if not chunks:
            logger.warning("No chunks provided for indexing")
            return

        self.collection.upsert(
            ids=[chunk.chunk_id for chunk in chunks],
            documents=[chunk.content for chunk in chunks],
            metadatas=[
                chunk.metadata.model_dump(mode="json")
                for chunk in chunks
            ],
        )

        logger.info(
            "Added or updated %d chunks in ChromaDB",
            len(chunks),
        )

    def get_document_metadata(
        self,
        source: str,
    ) -> dict[str, str | None] | None:
        """Retrieve metadata for an existing document."""

        results = self.collection.get(
            where={"source": source},
            include=["metadatas"],
        )

        if not results["metadatas"]:
            logger.info(
                "No existing metadata found for: %s",
                source,
            )
            return None

        metadata = results["metadatas"][0]

        logger.info(
            "Retrieved existing metadata for: %s",
            source,
        )

        return {
            "content_hash": metadata.get("content_hash"),
            "chunking_config": metadata.get("chunking_config"),
        }

    def delete_document(self, source: str) -> None:
        """Delete all chunks belonging to a document."""

        self.collection.delete(
            where={"source": source}
        )

        logger.info(
            "Deleted existing chunks for: %s",
            source,
        )

    def similarity_search(
        self,
        query: str,
        top_k: int = 10,
    ) -> list[dict]:
        """Retrieve the most similar document chunks."""

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        collection_count = self.collection.count()

        if collection_count == 0:
            logger.warning("ChromaDB collection is empty")
            return []

        results = self.collection.query(
            query_texts=[query],
            n_results=min(top_k, collection_count),
        )

        chunks = [
            {
                "chunk_id": chunk_id,
                "content": results["documents"][0][index],
                "metadata": results["metadatas"][0][index],
                "distance": results["distances"][0][index],
            }
            for index, chunk_id in enumerate(results["ids"][0])
        ]

        logger.info(
            "ChromaDB similarity search returned %d chunks",
            len(chunks),
        )

        return chunks
