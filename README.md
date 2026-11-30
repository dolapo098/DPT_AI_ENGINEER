# Department for Transport – AI Engineer Take-Home Exercise

## 1. Overview

This project implements a Retrieval-Augmented Generation (RAG) application that answers vehicle-related questions using a supplied collection of GOV.UK motoring documents.

The application combines document retrieval with a foundation model to generate responses grounded in the supplied information. It also includes an evaluation pipeline to assess retrieval and answer-generation quality using the supplied evaluation dataset.

### Objectives

- Process and index the supplied GOV.UK motoring documents.
- Retrieve relevant information in response to user questions.
- Generate context-grounded answers using a foundation model.
- Handle questions that cannot be supported by the supplied documents.
- Evaluate the quality of retrieval and generated responses.

## 2. Architecture

The application follows a Retrieval-Augmented Generation architecture.

1. **Document ingestion:** Processes the supplied GOV.UK motoring documents.
2. **Chunking:** Splits documents into smaller, overlapping text chunks.
3. **Embedding:** Converts text chunks into vector embeddings using Sentence Transformers.
4. **Vector storage:** Stores embeddings and associated document metadata in ChromaDB.
5. **Retrieval:** Retrieves relevant document chunks based on the user's question.
6. **Generation:** Passes the question and retrieved context to a foundation model to generate an answer.
7. **Evaluation:** Evaluates retrieval and generation quality using Ragas.

## 3. Technology Stack

| Technology               | Purpose                               |
| ------------------------ | ------------------------------------- |
| Python 3.13+             | Application development               |
| uv                       | Dependency and environment management |
| ChromaDB                 | Vector database                       |
| Sentence Transformers    | Text embeddings                       |
| Groq                     | Foundation model inference            |
| LangChain Text Splitters | Document chunking                     |
| Unstructured             | Document processing                   |
| Ragas                    | RAG evaluation                        |
| Pandas                   | Evaluation dataset processing         |
| Docker Compose           | Running ChromaDB                      |

## 4. Foundation Model

The application uses:

- **Model:** `openai/gpt-oss-120b`
- **Provider:** Groq
- **Integration:** Groq Python SDK

The foundation model receives the user's question alongside the retrieved document context. Its role is to generate a useful response based on the information provided, rather than relying solely on its pretrained knowledge.

The application uses configurable environment variables for model settings and API credentials.

## 5. Project Structure

```text
DepartmentOfTransportTask/
│
├── data/
│   ├── govuk_motoring_docs/
│   ├── eval_file.csv
│   ├── enriched_eval_file.csv
│   └── chroma/
│
├── src/
│   └── departmentoftransporttask/
│       ├── database/
│       ├── interface/
│       ├── model/
│       ├── prompt/
│       ├── ...
│
├── tests/                    # Automated tests, if added
├── main.py                   # Interactive CLI
├── run_ingestion.py           # Document ingestion
├── run_eval_dataset.py        # Evaluation pipeline
│
├── docker-compose.yml
├── Dockerfile
├── pyproject.toml
├── uv.lock
├── .env.example
├── .gitignore
└── README.md
```

## 6. Prerequisites

Before running the application, ensure you have:

- Python 3.13 or later.
- [uv](https://docs.astral.sh/uv/).
- [Docker Desktop](https://www.docker.com/products/docker-desktop/).
- A Groq API key.
- The required Unstructured API credentials, if using the configured Unstructured API.

## 7. Installation and Configuration

### 7.1 Clone the repository

```bash
git clone https://github.com/dolapo098/DPT_AI_ENGINEER.git
cd DPT_AI_ENGINEER
```

### 7.2 Install dependencies

```bash
uv sync
```

This creates the project environment and installs the dependencies defined in `pyproject.toml` and `uv.lock`.

### 7.3 Configure environment variables

Create a `.env` file in the project root, using `.env.example` as a template.

Configure the required credentials and application settings.

Example:

```env
# Groq
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
GROQ_TEMPERATURE=0.0

# ChromaDB
CHROMA_HOST=localhost
CHROMA_PORT=8000

# Embeddings
SENTENCE_TRANSFORMER_MODEL=all-MiniLM-L6-v2

# Chunking
CHUNK_SIZE=your_configured_chunk_size
CHUNK_OVERLAP=your_configured_chunk_overlap

# Retrieval
RELEVANCE_THRESHOLD=your_configured_threshold

# Unstructured
UNSTRUCTURED_API_KEY=your_unstructured_api_key
```

Replace the example values with the configuration used by your environment. Do not commit `.env` or expose API credentials.

## 8. Running the Application

### 8.1 Start ChromaDB

ChromaDB runs in Docker using Docker Compose.

```bash
docker compose up -d chroma
```

The database is accessible locally at:

```text
http://localhost:8000
```

Verify that ChromaDB is responding:

```powershell
Invoke-RestMethod http://localhost:8000/api/v2/heartbeat
```

### 8.2 Ingest the documents

Run the ingestion script:

```bash
uv run run_ingestion.py
```

The ingestion pipeline processes the supplied documents, creates text chunks, generates embeddings and stores them in ChromaDB.

Document metadata and content hashes are used to identify unchanged documents and avoid unnecessary reprocessing.

### 8.3 Run the question-answering application

```bash
uv run main.py
```

The application starts an interactive command-line interface where users can submit vehicle-related questions.

## 9. Evaluation

The project includes an evaluation pipeline that uses the supplied evaluation CSV.

Run the evaluation:

```bash
uv run run_eval_dataset.py
```

The evaluation pipeline:

1. Loads questions and reference answers from the supplied evaluation dataset.
2. Retrieves relevant context from ChromaDB.
3. Generates answers using the configured foundation model.
4. Evaluates the results using Ragas.
5. Saves the generated answers, retrieved context and evaluation results.

The enriched evaluation results are written to:

```text
data/enriched_eval_file.csv
```

### 9.1 Evaluation Metrics

The following Ragas metrics are used:

| Metric             | Purpose                                                                                          |
| ------------------ | ------------------------------------------------------------------------------------------------ |
| Faithfulness       | Measures whether generated answers are supported by the retrieved context.                       |
| Answer Relevancy   | Measures whether generated answers address the user's question.                                  |
| Answer Correctness | Measures the factual accuracy of generated answers against reference answers.                    |
| Context Precision  | Measures how relevant the retrieved context is, particularly in its ranking.                     |
| Context Recall     | Measures whether the retrieved context contains the information required to answer the question. |

These metrics provide quantitative insight into both retrieval and generation performance.

Evaluation results should be interpreted alongside individual examples, as aggregate scores alone may not reveal all failure modes.

## 10. Handling Unsupported Questions

The application uses retrieved document context to inform answer generation.

When relevant information cannot be found in the supplied documents, the application is designed to return a fallback response rather than present unsupported information as fact.

This is particularly important for government information services, where inaccurate vehicle-related guidance could mislead users.

## 11. Limitations and Future Improvements

The current implementation demonstrates an end-to-end RAG workflow. The following improvements could strengthen its reliability, observability and suitability for production use.

### 11.1 Observability and Monitoring

**LangSmith – LLM/RAG Observability**

Integrate LangSmith to provide end-to-end visibility into the RAG pipeline.

This would enable:

- Tracing individual requests across retrieval and generation.
- Inspecting retrieved document chunks and their relevance.
- Monitoring prompts, model responses, latency and token usage.
- Identifying failure points and performance bottlenecks.
- Comparing model and prompt configurations.

LangSmith would be introduced as the first observability improvement to make pipeline behaviour easier to inspect and debug.

**Sentry – Application Monitoring**

Integrate Sentry for application-level error monitoring.

This would enable:

- Automatic exception capture.
- Stack-trace inspection.
- Error grouping and diagnostics.
- Improved visibility into application reliability.

LangSmith would focus on LLM and RAG execution traces, while Sentry would focus on application errors.

### 11.2 Evaluation Improvements

**LLM-as-a-Judge**

Introduce an LLM-as-a-Judge approach to provide qualitative assessments of generated answers against clearly defined evaluation criteria.

Potential assessment areas include factual accuracy, faithfulness, completeness, relevance and appropriate handling of unsupported questions.

The judge's assessments should be calibrated against human-reviewed examples rather than treated as ground truth.

**Human Review and Annotation**

Introduce a human-in-the-loop evaluation process.

Human reviewers could:

- Review representative questions, retrieved context and generated answers.
- Annotate hallucinations, factual errors and incomplete responses.
- Assess whether answers are sufficiently supported by the supplied documents.
- Investigate disagreements between automated metrics and human assessments.
- Provide reviewed examples to improve prompts and calibrate the LLM judge.

Combining automated evaluation with human judgement would provide a stronger basis for assessing answer quality.

### 11.3 Retrieval Improvements

- Introduce hybrid retrieval combining vector similarity search with keyword-based retrieval, potentially using Reciprocal Rank Fusion (RRF).
- Investigate reranking to improve the relevance of retrieved chunks.
- Evaluate alternative embedding models and retrieval strategies.
- Systematically tune chunk size, overlap and relevance thresholds.

### 11.4 Application Robustness

- Improve handling of ambiguous and multi-part questions.
- Introduce more comprehensive retry and timeout strategies for external services.
- Improve resilience to vector database and LLM provider failures.
- Introduce automated tests for critical application behaviours, including prompt output-format compliance.

### 11.5 Production Readiness

- Introduce automated tests and CI/CD quality checks.
- Establish monitoring and alerting procedures.
- Consider containerising the complete application for consistent deployment.
- Introduce appropriate authentication and access controls if exposed beyond a local CLI.

## 12. AI-Assisted Development

ChatGPT was used as an AI-assisted development tool to support implementation discussions, debugging, code review, documentation and exploration of architectural decisions.

Generated suggestions were reviewed and adapted as part of the development process. The candidate is responsible for understanding and explaining the submitted implementation and its design decisions.

## 13. Reproducibility and Data

- The supplied GOV.UK motoring documents form the application's knowledge base.
- The supplied evaluation CSV provides the evaluation questions and reference answers.
- ChromaDB stores the document embeddings and metadata.
- The enriched evaluation CSV records generated answers, retrieved context and evaluation results.
- `uv.lock` provides a reproducible dependency installation.

The ChromaDB data directory is persisted locally, allowing the indexed collection to be reused without repeating document ingestion unnecessarily.

## 14. Quick Reference

| Task                 | Command                       |
| -------------------- | ----------------------------- |
| Install dependencies | `uv sync`                     |
| Start ChromaDB       | `docker compose up -d chroma` |
| Ingest documents     | `uv run run_ingestion.py`     |
| Start CLI            | `uv run main.py`              |
| Run evaluation       | `uv run run_eval_dataset.py`  |
| Stop ChromaDB        | `docker compose down`         |

## Repository

[GitHub – DPT AI Engineer](https://github.com/dolapo098/DPT_AI_ENGINEER)
