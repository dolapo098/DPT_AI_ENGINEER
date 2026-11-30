import pytest

from departmentoftransporttask.request_query import RequestQuery


class TestRequestQuery:
    def test_rejects_empty_input(self):
        assert RequestQuery()._validate_input("") == "Please enter a question."

    def test_rejects_excessively_long_input(self):
        query = "a" * 2001

        result = RequestQuery()._validate_input(query)

        assert "too long" in result

    def test_accepts_input_at_maximum_length(self):
        query = "a" * 2000

        assert RequestQuery()._validate_input(query) is None

    def test_accepts_valid_vehicle_question(self):
        assert RequestQuery()._validate_input("How do I tax my vehicle?") is None

    @pytest.mark.parametrize(
        "query",
        [
            "My card number is 4532015112830366",
            "My password is secret123",
            "My NI number is AB123456C",
        ],
    )
    def test_rejects_sensitive_information(self, query):
        assert RequestQuery()._contains_sensitive_information(query)

    def test_does_not_flag_invalid_card_checksum(self):
        assert not RequestQuery()._contains_sensitive_information("My reference number is 4532015112830367")

    def test_does_not_flag_vehicle_identification_question(self):
        assert not RequestQuery()._contains_sensitive_information("How do I find my vehicle identification number?")

    @pytest.mark.parametrize("exception", [KeyboardInterrupt, EOFError])
    def test_exits_gracefully_on_input_interruption(self, monkeypatch, exception):
        def interrupted_input(_):
            raise exception

        monkeypatch.setattr("builtins.input", interrupted_input)

        assert RequestQuery().user_input() == ""
