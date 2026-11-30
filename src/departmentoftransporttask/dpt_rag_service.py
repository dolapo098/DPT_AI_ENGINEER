import logging

from departmentoftransporttask.interface.i_dpt_rag_service import IDPTRAGService
from departmentoftransporttask.interface.i_llm import ILLM
from departmentoftransporttask.interface.i_retriever import IRetriever
from departmentoftransporttask.model import LLMError
from departmentoftransporttask.prompt import (
    DPT_SYSTEM_PROMPT,
    rag_question_answering_prompt,
)
from departmentoftransporttask.request_query import RequestQuery

logger = logging.getLogger(__name__)


class DPTRAGService(IDPTRAGService):
    """Coordinates the Department for Transport RAG application."""

    def __init__(
        self,
        request_query: RequestQuery,
        retriever: IRetriever,
        llm: ILLM,
    ):
        self.request_query = request_query
        self.retriever = retriever
        self.llm = llm

    def run(self) -> str:
        """Run the Department for Transport RAG application."""

        # Collect the user's question.
        user_query = self.request_query.user_input()

        if not user_query:
            logger.info("User exited the application")
            return "Goodbye!"

        logger.info("Received user query")

        # Retrieve relevant document chunks.
        relevant_chunks = self.retriever.retrieve(user_query)

        if not relevant_chunks:
            logger.warning("No relevant document chunks found")
            return (
                "I'm sorry, but I couldn't find sufficient information "
                "in the supplied Department for Transport documents "
                "to answer your question."
            )

        # Build the prompt using the retrieved context.
        prompt = rag_question_answering_prompt(
            system_prompt=DPT_SYSTEM_PROMPT,
            question=user_query,
            chunks=relevant_chunks,
        )
        logger.info("Built RAG prompt")

        # Generate an answer using the LLM.
        try:
            response = self.llm.invoke(prompt)
            logger.info("Generated response successfully")
            return response.parsed

        except LLMError:
            logger.exception("Failed to generate an LLM response")
            return "I'm sorry, but I couldn't generate an answer at the moment. Please try again later."
