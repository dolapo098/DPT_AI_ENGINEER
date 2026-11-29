import logging
import os
import re
import unicodedata
import hashlib
from pathlib import Path
from dotenv import load_dotenv
from unstructured_client import UnstructuredClient
from unstructured_client.models import operations, shared
from unstructured_client.models.errors import SDKError
from departmentoftransporttask.model import (
    Document,
    DocumentElement,
    DocumentMetaData,
    ProcessedDocument
)
from departmentoftransporttask.interface.i_chunking_pipeline import IChunkingPipeline
from departmentoftransporttask.database.vector_db import VectorDB

load_dotenv()
logger = logging.getLogger(__name__)


class IngestionPipeline:
    """Reads documents, cleans content, partitions and creates chunks."""

    SEPARATOR = re.compile(r"^-{10,}\s*$", re.MULTILINE)
    EMPTY_BULLET = re.compile(r"^[-*•][ \t]*\n+(?=\S)", re.MULTILINE)
    NOISE_LINES = {"start now"}
    QUOTES = str.maketrans(
        {"‘": "'", "’": "'", "“": '"', "”": '"'}
    )

    def __init__(
        self,
        documents_directory: str | Path,
        vector_db: VectorDB,
        chunking_pipeline: IChunkingPipeline,
        client = None,
    ):
        self.documents_directory = Path(documents_directory)
        self.vector_db = vector_db
        self.client = client or self.create_client()
        self.chunking_pipeline = chunking_pipeline

    @staticmethod
    def create_client() -> UnstructuredClient:
        api_key = os.getenv("UNSTRUCTURED_API_KEY")

        if not api_key:
            raise ValueError("UNSTRUCTURED_API_KEY environment variable is missing")
        
        return UnstructuredClient(api_key_auth=api_key)

    
    def load_documents(self) -> None:
        """Load, partition and chunk every .txt file."""

        files = sorted(self.documents_directory.glob("*.txt"))
        logger.info("Found %d text files", len(files))

        for file_path in files:
            try:
                document = self.load_document(file_path)
                source = document.document_metadata.source

                current_hash = document.document_metadata.content_hash
                current_chunking_config = document.document_metadata.chunking_config

                # Check whether the document already exists.
                existing_metadata = self.vector_db.get_document_metadata(source)

                logger.info("Source: %s", source)
                logger.info("Existing metadata: %s", existing_metadata)
                logger.info("Current content hash: %s", current_hash)
                logger.info("Current chunking config: %s", current_chunking_config)

                # Skip only when content and chunking configuration are unchanged.
                if (
                    existing_metadata is not None
                    and existing_metadata.get("content_hash") == current_hash
                    and existing_metadata.get("chunking_config") == current_chunking_config
                ):
                    logger.info("Skipping unchanged document: %s", file_path.name)
                    continue

                elements = self.parse_content(document.content)

                processed_document = ProcessedDocument(
                    document_metadata=document.document_metadata,
                    elements=elements,
                )

                document_chunks = self.chunking_pipeline.create_chunks(
                    processed_document
                )

                # Remove old chunks if the document or configuration has changed.
                if existing_metadata is not None:
                    logger.info(
                        "Document or chunking configuration changed, replacing: %s",
                        file_path.name,
                    )
                    self.vector_db.delete_document(source)

                self.vector_db.add_documents(document_chunks)

                logger.info(
                    "Indexed %d chunks from %s",
                    len(document_chunks),
                    file_path.name,
                )

            except (ValueError, SDKError) as error:
                logger.error("Skipping %s: %s", file_path.name, error)


    def load_document(self, file_path: Path) -> Document:
        """Read one file into a Document with validated metadata and cleaned content."""

        text = file_path.read_text(encoding="utf-8-sig")
        metadata, content = self.extract_metadata_content(text)
        content = self.clean_content(content)

        if not content:
            raise ValueError("Document content is empty")

        content_hash = self.generate_content_hash(content)
        document_metadata = DocumentMetaData(
            **metadata,
            content_hash=content_hash,
            chunking_config= self.chunking_pipeline.config,
        )

        return Document(
            document_metadata=document_metadata,
            content=content,
        )

    def extract_metadata_content(self, text: str) -> tuple[dict[str, str], str]:
        """Split a file into header fields and body text."""

        parts = self.SEPARATOR.split(text, maxsplit=1)

        if len(parts) != 2:
            raise ValueError("Header separator line not found")

        header, content = parts
        metadata = {}

        for line in header.strip().splitlines():

            if ":" not in line:
                continue

            key, value = line.split(":", maxsplit=1)
            metadata[key.strip().lower().replace(" ", "_")] = value.strip()

        return metadata, content.strip()

    def clean_content(self, content: str) -> str:
        """Clean document text while preserving its original wording."""

        content = unicodedata.normalize("NFC", content).replace("\xa0", " ")

        lines = [line.rstrip() for line in content.split("\n")]
        lines = [
            line for line in lines
            if line.strip().lower() not in self.NOISE_LINES
        ]
        content = "\n".join(lines)

        content = self.EMPTY_BULLET.sub("- ", content)
        content = re.sub(r"\n{3,}", "\n\n", content).strip()
        content = self.join_table_rows(content)

        return content.translate(self.QUOTES)

    @staticmethod
    def join_table_rows(content: str) -> str:
        """Join table cells into rows while keeping rows separate."""

        output: list[str] = []

        for block in re.split(r"\n\s*\n", content):
            lines = [line for line in block.split("\n") if line.strip()]
            is_row = bool(lines) and all(
                line.lstrip().startswith("|") for line in lines
            )

            if is_row:
                output.append(
                    " | ".join(line.lstrip()[1:].strip() for line in lines)
                )
            else:
                output.append(block)

        return "\n\n".join(output)

    @staticmethod
    def generate_content_hash(content: str) -> str:
        """Generate a SHA-256 hash for document content."""

        return hashlib.sha256(
            content.encode("utf-8")
        ).hexdigest()

    def parse_content(self, content: str) -> list[DocumentElement]:
        """Partition cleaned text into typed document elements."""

        files = shared.Files(
            content=content.encode("utf-8"),
            file_name="document.txt",
        )

        request = operations.PartitionRequest(
            partition_parameters=shared.PartitionParameters(files=files)
        )

        response = self.client.general.partition(request=request)

        return [
            DocumentElement(
                type=element.get("type", ""),
                text=element["text"],
            )
            for element in response.elements
            if element.get("text", "").strip()
        ]