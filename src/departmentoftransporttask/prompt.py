"""Prompt templates for the Department for Transport RAG application."""

from typing import TypedDict
from departmentoftransporttask.model import Chunk

DPT_SYSTEM_PROMPT = (
    "You are a helpful assistant answering questions about "
    "UK vehicle-related matters using Department for Transport documents."
)

RAG_QUESTION_ANSWERING = """{system_prompt}

Your task is to answer the USER QUESTION using only the RETRIEVED CONTEXT.

Follow these instructions carefully:

1. Use only information explicitly stated in the retrieved context.
2. Do not use your prior knowledge to fill gaps in the retrieved information.
3. Do not invent facts, requirements, URLs, procedures or recommendations.
4. Every factual claim in your answer must be supported by the retrieved context.
5. If the context does not contain sufficient information to answer the question,
   clearly explain what information is missing.
6. If only part of the question can be answered, answer that part and identify
   what cannot be established from the supplied documents.
7. Where possible, identify the source document supporting your answer.
8. Provide a clear, concise and well-structured response.

RETRIEVED CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

class RAGPromptKwargs(TypedDict):
    """Required arguments for RAG question-answering prompts."""

    system_prompt: str
    question: str
    context: str

def rag_question_answering_prompt(system_prompt: str, question: str, chunks: list[Chunk]) -> str:
    """Generate a prompt for answering a question using retrieved chunks."""

    context = "\n\n".join(
        (
            f"Source: {chunk.metadata.title}\n"
            f"URL: {chunk.metadata.source}\n"
            f"Content: {chunk.content}"
        )
        for chunk in chunks
    )

    return RAG_QUESTION_ANSWERING.format(
        system_prompt=system_prompt,
        question=question,
        context=context,
    )