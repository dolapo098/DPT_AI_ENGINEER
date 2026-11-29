class RequestQuery:
    """Handles user input through the command-line interface."""

    def user_input(self) -> str:
        ai_welcome_message = (
            "DPT_HelpLine: Hi! How can I help with your vehicle-related matters?\n"
            "User_Query: "
        )

        user_response = input(ai_welcome_message).strip()

        return user_response