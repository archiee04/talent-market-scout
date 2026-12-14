"""LLM access with retries and a fallback model.

`structured(Model)` returns a runnable that:
  1. asks the primary Gemini model for output matching the Pydantic schema,
  2. retries (with backoff) on API errors *and* on malformed output,
  3. falls back to a second, lighter model if the primary keeps failing.
"""

import warnings
from functools import lru_cache

from langchain_core.runnables import RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI

from scout import config

# Some Gemini models ignore temperature and warn on every call; we pass it for
# the models that honour it, and silence the noise for the ones that don't.
warnings.filterwarnings("ignore", message=".*uses fixed sampling defaults.*")


@lru_cache(maxsize=4)
def chat_model(model: str) -> ChatGoogleGenerativeAI:
    if not config.GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not set. Copy .env.example to .env and fill it in.")
    return ChatGoogleGenerativeAI(
        model=model,
        api_key=config.GEMINI_API_KEY,
        temperature=0,
        timeout=config.LLM_TIMEOUT_SECONDS,
        max_retries=1,  # client-level; we add our own retry below
    )


def _with_retry(runnable):
    # Gemini free tier returns transient 503 "high demand" often; back off ~2s, 4s, 8s.
    return runnable.with_retry(stop_after_attempt=3, wait_exponential_jitter=True,
                               exponential_jitter_params={"initial": 2, "max": 15})


class MalformedOutput(ValueError):
    """Raised when the model returns nothing parseable, so retry/fallback kick in."""


def _require(result):
    if result is None:
        raise MalformedOutput("model returned no parseable structured output")
    return result


def structured(schema):
    """Primary model -> retry -> fallback model -> retry, all returning `schema`."""

    def build(model_name: str):
        chain = chat_model(model_name).with_structured_output(schema) | RunnableLambda(_require)
        return _with_retry(chain)

    return build(config.GEMINI_MODEL).with_fallbacks([build(config.GEMINI_FALLBACK_MODEL)])


def with_tools(tools):
    """Model with tools bound (for the fetch step), primary with fallback."""
    primary = _with_retry(chat_model(config.GEMINI_MODEL).bind_tools(tools))
    fallback = _with_retry(chat_model(config.GEMINI_FALLBACK_MODEL).bind_tools(tools))
    return primary.with_fallbacks([fallback])
