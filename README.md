# Department for Transport – AI Engineer Take-Home Exercise

## 1. Overview

This project implements a Retrieval-Augmented Generation (RAG) application that answers vehicle-related questions using a supplied collection of GOV.UK motoring documents.

The application retrieves relevant information from the document collection and uses a foundation model to generate answers grounded in the retrieved context. It is designed to provide useful responses while avoiding unsupported claims when the available documents do not contain sufficient information.

## 2. Solution Architecture

The application follows a RAG architecture:

1. **Document ingestion:** Processes the supplied GOV.UK motoring documents.
2. **Document chunking:** Splits documents into smaller text chunks.
3. **Embedding generation:** Converts chunks into vector embeddings.
4. **Vector storage:** Stores embeddings and metadata in ChromaDB.
5. **Retrieval:** Finds relevant document chunks for a user's question.
6. **Answer generation:** Uses the retrieved context to generate a grounded response.

## 3. Technology Stack

- **Python 3.13+** – Application implementation.
- **uv** – Dependency and project management.
- **ChromaDB** – Vector database for document embeddings and retrieval.
- **Sentence Transformers (`all-MiniLM-L6-v2`)** – Text embedding model.
- **Groq** – Foundation model inference.
- **OpenAI GPT-OSS 120B (`openai/gpt-oss-120b`)** – Language model.
- **Unstructured API** – Document processing.
- **LangChain Text Splitters** – Document chunking.
- **Ragas** – RAG evaluation.
- **Pytest** – Automated testing.
- **Ruff** – Code formatting and linting.
- **Docker Compose** – ChromaDB service.

## 4. Project Setup

### Prerequisites

- Python 3.13 or later
- uv
- Docker Desktop
- Groq API key
- Unstructured API key

### Install dependencies

Clone the repository and navigate to the project directory:

```bash
git clone https://github.com/dolapo098/DPT_AI_ENGINEER.git
cd DPT_AI_ENGINEER
```

Install the project dependencies:

```bash
uv sync
```

### Environment configuration

Create a `.env` file in the project root and configure the required environment variables:

```env
GROQ_API_KEY=
UNSTRUCTURED_API_KEY=

GROQ_MODEL=openai/gpt-oss-120b
GROQ_TEMPERATURE=

CHROMA_HOST=localhost
CHROMA_PORT=8000

SENTENCE_TRANSFORMER_MODEL=all-MiniLM-L6-v2

CHUNK_SIZE=
CHUNK_OVERLAP=
RELEVANCE_THRESHOLD=
```

Provide the appropriate values for the configuration variables. Keep API keys and other secrets out of source control.

## 5. Document Ingestion

The supplied GOV.UK motoring documents are stored in `data/govuk_motoring_docs`.

Run the ingestion pipeline:

```bash
uv run run_ingestion.py
```

The pipeline processes the documents, generates chunks and embeddings, and stores them in ChromaDB.

Document metadata includes source information, retrieval details, content hashes and chunking configuration.

Content hashes and chunking configuration are used to identify unchanged documents and avoid unnecessary reprocessing. When a document changes, its existing chunks are replaced with newly processed chunks.

## 6. Question Answering

Start the application:

```bash
uv run main.py
```

The application provides an interactive command-line interface for vehicle-related questions.

For each query, the system retrieves relevant document chunks and supplies them as context to the language model. The generated response is intended to remain grounded in the supplied information.

If relevant information cannot be retrieved, the application uses a fallback response rather than presenting unsupported information as fact.

### Input validation

The application includes basic input validation to handle:

- Empty queries.
- Queries exceeding the configured maximum length.
- Potential payment-card details.
- Password-related input.
- UK National Insurance number patterns.

Payment-card candidates are checked using the Luhn algorithm to reduce false positives. Invalid or sensitive inputs are rejected before retrieval and language-model invocation.

The application also handles graceful termination through commands such as `exit` and `quit`, as well as keyboard interruption and end-of-input.

## 7. Evaluation

The project includes an evaluation pipeline using the supplied evaluation dataset.

Run the evaluation:

```bash
uv run run_eval_dataset.py
```

The evaluation pipeline uses Ragas to assess different aspects of RAG performance, including:

- **Faithfulness** – Whether generated answers are supported by the retrieved context.
- **Answer relevancy** – Whether answers address the questions asked.
- **Answer correctness** – Whether answers are factually correct against the reference answers.
- **Context precision** – Whether retrieved context is relevant to the question.
- **Context recall** – Whether the retrieved context contains the information needed to answer the question.

Evaluation results are written to `data/enriched_eval_file.csv`. This is a generated output and is not included in source control. The original supplied evaluation dataset, `data/eval_file.csv`, is preserved.

Evaluation results depend on successful model and evaluation-metric execution, including the availability of external API services and their rate limits.

## 8. Running the Application

### 8.1 Start ChromaDB

ChromaDB runs in a Docker container using Docker Compose:

```bash
docker compose up -d chroma
```

The service uses the `chromadb/chroma:1.5.3` image and is exposed locally on port `8000`. Its data is persisted in `data/chroma` through a Docker bind mount.

The application connects using `CHROMA_HOST=localhost` and `CHROMA_PORT=8000`. It uses the `dpt_documents` collection with cosine distance for similarity search.

To stop ChromaDB:

```bash
docker compose down
```

### 8.2 Ingest documents

```bash
uv run run_ingestion.py
```

### 8.3 Start the question-answering application

```bash
uv run main.py
```

### 8.4 Run evaluation

```bash
uv run run_eval_dataset.py
```

## 9. Testing and Code Quality

Run the automated tests:

```bash
uv run pytest
```

Run Ruff checks:

```bash
uv run ruff check .
uv run ruff format --check .
```

The automated tests cover query validation and key RAG service behaviours, including rejection of invalid inputs and graceful application termination.

## 10. Limitations and Future Improvements

Potential improvements include:

- Introducing hybrid retrieval combining vector search and keyword-based retrieval.
- Expanding automated integration tests and output-format compliance tests.
- Improving evaluation coverage and consistency.
- Adding more comprehensive sensitive-data detection.
- Improving retrieval quality through further experimentation with chunking and relevance thresholds.

## 11. AI-Assisted Development

AI-assisted development tools were used during the implementation to support code development, debugging, documentation and exploration of design decisions.

The architecture, implementation choices, testing and evaluation approach were reviewed and validated as part of the development process.
