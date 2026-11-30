import logging

from departmentoftransporttask.database.chroma_db_adapter import ChromaAdapter
from departmentoftransporttask.dpt_rag_service import DPTRAGService
from departmentoftransporttask.interface.i_dpt_rag_service import IDPTRAGService
from departmentoftransporttask.interface.i_retriever import IRetriever
from departmentoftransporttask.llm import GroqLLM
from departmentoftransporttask.request_query import RequestQuery
from departmentoftransporttask.retriever import Retriever


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # Initialise the vector database
    vector_db = ChromaAdapter(collection_name="dpt_documents")

    # Initialise the application components
    request_query = RequestQuery()
    retriever: IRetriever = Retriever(vector_db)
    llm = GroqLLM()

    # Inject dependencies into the RAG service
    rag_service: IDPTRAGService = DPTRAGService(
        request_query=request_query,
        retriever=retriever,
        llm=llm,
    )

    # Start the application and display the response
    response = rag_service.run()

    if response:
        print(response)
    else:
        print(
            "I'm sorry, but I couldn't find sufficient information "
            "in the supplied Department for Transport documents "
            "to answer your question."
        )


if __name__ == "__main__":
    main()
