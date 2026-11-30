import logging
import os
import time

from dotenv import load_dotenv
from groq import Groq, GroqError, RateLimitError

from departmentoftransporttask.interface.i_llm import ILLM
from departmentoftransporttask.model import LLMError, LLMResponse

load_dotenv()

logger = logging.getLogger(__name__)


class GroqLLM(ILLM):
    """Groq implementation of the LLM interface."""

    MAX_RETRIES = 5

    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY")
        model = os.getenv("GROQ_MODEL")

        if not api_key:
            raise ValueError("GROQ_API_KEY must be configured.")

        if not model:
            raise ValueError("GROQ_MODEL must be configured.")

        self.model = model

        # Disable SDK retries because we handle retries ourselves.
        self.client = Groq(
            api_key=api_key,
            max_retries=0,
        )

    def invoke(self, prompt: str) -> LLMResponse:
        """Send a prompt to Groq, retrying when rate limited.

        Raises:
            LLMError: if Groq stays rate limited or the request fails.
        """

        for attempt in range(self.MAX_RETRIES + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "user",
                            "content": prompt,
                        }
                    ],
                    temperature=0,
                )

                return LLMResponse(parsed=response.choices[0].message.content or "")

            except RateLimitError as error:
                if attempt == self.MAX_RETRIES:
                    logger.error(
                        "Groq rate limit exceeded after %d retries.",
                        self.MAX_RETRIES,
                    )
                    raise LLMError("Groq rate limit exceeded.") from error

                delay = self._retry_delay(error, attempt)

                logger.warning(
                    "Rate limited. Retrying in %.0f seconds (retry %d of %d).",
                    delay,
                    attempt + 1,
                    self.MAX_RETRIES,
                )

                time.sleep(delay)

            except GroqError as error:
                raise LLMError("Groq request failed.") from error

        raise LLMError("Retry loop ended without a result.")

    @staticmethod
    def _retry_delay(error: RateLimitError, attempt: int) -> float:
        """Use Groq's retry-after header when available."""

        retry_after = error.response.headers.get("retry-after")

        if retry_after:
            try:
                return float(retry_after) + 1
            except ValueError:
                pass

        return min(2**attempt * 2, 60)
