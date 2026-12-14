"""
The chat model: creating it, calling it (with one careful retry), and explaining its errors.

Single responsibility: everything about talking to Gemini through LangChain.
LLMClient.model() returns a LangChain Runnable (tool-bound chat model wrapped
in `.with_retry`), so graph.py simply chains `AGENT_PROMPT | llm.model()`, and
tests plug in a scripted fake (a RunnableLambda) without touching other code.
"""

from __future__ import annotations

import logging
import warnings
from typing import Callable, Sequence

from google.genai import errors as google_errors     # Google's own error classes
# LangChain's provider-neutral error types.
from langchain_core.exceptions import ModelError, ModelNotFoundError, ModelRateLimitError
from langchain_core.rate_limiters import BaseRateLimiter
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_google_genai.chat_models import ChatGoogleGenerativeAIError

from greenfield.config import Settings
from greenfield.rag.loader import contact_phone

log = logging.getLogger("greenfield")

# Some Gemini models (e.g. gemini-3.5-flash-lite) use fixed sampling and ignore
# `temperature`; LangChain warns about that on every call. Harmless, so hide it.
warnings.filterwarnings("ignore", message=r".*uses fixed sampling defaults.*")

# Gemini's own content filters, set explicitly (instead of relying on defaults):
# block harassment, hate, sexual and dangerous content from medium probability up.
# A blocked reply comes back empty; graph.py then sends a safe fallback reply.
def safety_settings() -> dict:
    from langchain_google_genai import HarmBlockThreshold, HarmCategory
    level = HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE
    return {HarmCategory.HARM_CATEGORY_HARASSMENT: level,
            HarmCategory.HARM_CATEGORY_HATE_SPEECH: level,
            HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: level,
            HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: level}


SERVER_ERROR_RETRY_SECONDS = 2   # one retry when Gemini is overloaded (5xx), never for 429

# Errors that mean "the model can't be used right now" (not bugs in our code).
MODEL_ERRORS = (ModelError, ChatGoogleGenerativeAIError, google_errors.APIError, RuntimeError, OSError)


def gemini_model_factory(settings: Settings, tools: Sequence[BaseTool],
                         rate_limiter: BaseRateLimiter | None = None) -> Callable[[], Runnable]:
    """Return a function that creates the tool-bound Gemini chat model.

    A factory (instead of a model) so the model is created lazily, on the first
    chat message: the server starts, and tests run, without an API key.
    rate_limiter: optional LangChain rate limiter (used by the evaluation, which
    sends many requests in a row and must stay under the free-tier limit).
    """
    def create() -> Runnable:
        if not settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        # Imported here: only needed when a real model is created.
        from langchain_google_genai import ChatGoogleGenerativeAI
        llm = ChatGoogleGenerativeAI(
            model=settings.chat_model,
            google_api_key=settings.gemini_api_key,
            temperature=0.2,  # low randomness: we want consistent, factual answers
            # One attempt only: the client would otherwise retry up to 6 times, including
            # on 429 (quota). LLMClient adds LangChain's .with_retry for 5xx only.
            max_retries=1,
            rate_limiter=rate_limiter,
            safety_settings=safety_settings(),
        )
        # bind_tools converts the LangChain tools to Gemini function declarations
        # and attaches them to every request, so Gemini can answer with tool calls.
        return llm.bind_tools(list(tools))
    return create


class LLMClient:
    """Holds the chat model; created on first use and retried ONCE on 5xx errors."""

    def __init__(self, model_factory: Callable[[], Runnable], retry_seconds: float = SERVER_ERROR_RETRY_SECONDS):
        self._model_factory = model_factory
        self._model: Runnable | None = None       # created on first use
        self.retry_seconds = retry_seconds

    def model(self) -> Runnable:
        """The chat model as a Runnable (raises RuntimeError without an API key).

        `.with_retry` is LangChain's retry wrapper. A 5xx ("model is experiencing
        high demand") is usually over in seconds, so one short retry saves the
        customer from an error. 429 (quota used up) is a different error class and
        is never retried: that would only burn more of the free-tier quota.
        Retrying is safe because a model call has no side effects; tools run afterwards.
        """
        if self._model is None:
            self._model = self._model_factory().with_retry(
                retry_if_exception_type=(google_errors.ServerError,),  # LangChain's 5xx errors subclass this
                stop_after_attempt=2,                                   # first try + one retry
                wait_exponential_jitter=True,
                # initial = max = retry_seconds and no jitter -> exactly one fixed pause.
                exponential_jitter_params={"initial": self.retry_seconds, "max": self.retry_seconds,
                                           "jitter": 0},
            )
        return self._model


class GeminiUnavailable(Exception):
    """Raised when Gemini can't be used; carries a customer-friendly message."""

    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.message = message          # shown in the chat UI
        self.status_code = status_code  # HTTP status returned to the browser


def describe_gemini_error(err: Exception, model_name: str) -> GeminiUnavailable:
    """Turn a technical error into a friendly message + HTTP status code."""
    phone = contact_phone()   # every error message offers the phone number
    if isinstance(err, RuntimeError):
        # Raised by the model factory when there is no API key.
        return GeminiUnavailable("The assistant isn't configured yet (missing Gemini API key). "
                                 f"Please call us on {phone}.", 503)
    if isinstance(err, ModelRateLimitError):
        # HTTP 429: the free-tier quota is used up.
        return GeminiUnavailable("I'm receiving more requests than my free AI quota allows right now. "
                                 f"Please wait a minute and try again, or call us on {phone}.", 429)
    if isinstance(err, ModelNotFoundError):
        # Usually a retired/misspelled model name: tell the developer in the log.
        log.error("Gemini model '%s' was not found. Set GEMINI_MODEL in .env to a model your key supports.",
                  model_name)
    # Anything else (overloaded, network down, ...): generic friendly message.
    return GeminiUnavailable("The AI assistant is temporarily unavailable. Please try again shortly, "
                             f"or call us on {phone}.", 503)
