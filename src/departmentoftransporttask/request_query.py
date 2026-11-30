import re


class RequestQuery:
    """Handles user input and basic validation through the CLI."""

    MAX_QUERY_LENGTH = 2000

     # Payment card validation
    MIN_CARD_LENGTH = 13
    MAX_CARD_LENGTH = 19

    # National Insurance number structure
    NI_PREFIX_LENGTH = 2
    NI_DIGIT_LENGTH = 6

    # Luhn checksum
    LUHN_POSITION_INTERVAL = 2
    LUHN_MULTIPLIER = 2
    LUHN_MAX_DIGIT = 9

    CARD_PATTERN = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
    PASSWORD_PATTERN = re.compile(
        r"\b(?:my\s+)?password\s*(?:is|:)\s*\S+",
        re.IGNORECASE,
    )
    NI_NUMBER_PATTERN = re.compile(
        r"\b(?!BG|GB|NK|KN|NT|TN|ZZ)[A-CEGHJ-PR-TW-Z]{2}\s?\d{6}\s?[A-D]\b",
        re.IGNORECASE,
    )

    def user_input(self) -> str:
        """Collect and validate user input."""

        welcome_message = "DPT_HelpLine: Hi! How can I help with your vehicle-related matters?\nUser_Query: "

        while True:
            try:
                user_response = input(welcome_message).strip()
            except (KeyboardInterrupt, EOFError):
                print("\nGoodbye!")
                return ""

            validation_message = self._validate_input(user_response)

            if validation_message:
                print(validation_message)
                continue

            return user_response

    def _validate_input(self, query: str) -> str | None:
        """Validate user input before passing it to the RAG pipeline."""

        if not query:
            return "Please enter a question."

        if len(query) > self.MAX_QUERY_LENGTH:
            return f"Your question is too long. Please keep it under {self.MAX_QUERY_LENGTH} characters."

        if self._contains_sensitive_information(query):
            return (
                "Please do not share sensitive personal information, "
                "such as payment-card details, National Insurance numbers "
                "or passwords."
            )

        return None

    @classmethod
    def _contains_sensitive_information(cls, query: str) -> bool:
        """Detect common payment-card, password and NI number patterns."""

        if cls.PASSWORD_PATTERN.search(query):
            return True

        if cls.NI_NUMBER_PATTERN.search(query):
            return True

        for match in cls.CARD_PATTERN.finditer(query):
            digits = re.sub(r"\D", "", match.group())

            if cls._is_luhn_valid(digits):
                return True

        return False

    @staticmethod
    def _is_luhn_valid(cls, number: str) -> bool:
        """Check whether a number passes the Luhn checksum."""

        total = 0

        for index, digit in enumerate(reversed(number)):
            value = int(digit)

            if index % cls.LUHN_POSITION_INTERVAL == 1:
                value *= cls.LUHN_MULTIPLIER

                if value > cls.LUHN_MAX_DIGIT:
                    value -= cls.LUHN_MAX_DIGIT

            total += value

        return total % cls.LUHN_POSITION_INTERVAL == 0
