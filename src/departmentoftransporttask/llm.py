import logging
import os
from dotenv import load_dotenv
from groq import Groq, APIError

from departmentoftransporttask.interface.i_llm import ILLM
from departmentoftransporttask.model import LLMResponse

load_dotenv()

logger = logging.getLogger(__name__)


class GroqLLM(ILLM):
    """Groq implementation of the LLM interface."""

    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY")
        model = os.getenv("GROQ_MODEL")
        temperature = os.getenv("GROQ_TEMPERATURE")

        if not api_key:
            raise ValueError("GROQ_API_KEY must be configured.")

        if not model:
            raise ValueError("GROQ_MODEL must be configured.")

        if temperature is None:
            raise ValueError("GROQ_TEMPERATURE must be configured.")

        self.temperature = float(temperature)

        if not 0 <= self.temperature <= 2:
            raise ValueError(
                "GROQ_TEMPERATURE must be between 0 and 2."
            )

        self.model = model
        self.client = Groq(api_key=api_key)

    def invoke(self, prompt: str) -> LLMResponse:
        """Send a prompt to Groq and return the generated response."""

        logger.info("Sending request to Groq using model %s", self.model)

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=self.temperature,
            )

            if not response.choices:
                raise RuntimeError("The LLM returned no response choices.")

            content = response.choices[0].message.content

            if not content:
                raise RuntimeError("The LLM returned an empty response.")

            logger.info("Received response successfully from Groq")

            return LLMResponse(parsed=content)

        except APIError as error:
            logger.exception("Groq API request failed")

            raise RuntimeError(
                "Failed to generate a response using the Groq API."
            ) from error
