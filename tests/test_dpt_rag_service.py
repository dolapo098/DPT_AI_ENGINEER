from unittest.mock import Mock

from departmentoftransporttask.dpt_rag_service import DPTRAGService


class TestDPTRAGService:
    def test_does_not_retrieve_or_invoke_llm_when_user_exits(self):
        request_query = Mock()
        request_query.user_input.return_value = ""

        retriever = Mock()
        llm = Mock()

        service = DPTRAGService(request_query, retriever, llm)

        assert service.run() == "Goodbye!"

        retriever.retrieve.assert_not_called()
        llm.invoke.assert_not_called()
