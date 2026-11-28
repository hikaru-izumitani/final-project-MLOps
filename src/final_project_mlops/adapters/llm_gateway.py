"""Gateway to an LLM (outbound adapter): implements the Narrator port.

Groq by default, through the OpenAI SDK (Groq serves an OpenAI-compatible API, so
OpenAI, Gemini or OpenRouter work by changing LLM_PROVIDER). The only module in the
API that imports openai.

- async (AsyncOpenAI): while one request waits seconds for the LLM, the event loop
  serves others; no thread is held per waiting request.
- synchronous for the caller: GET /predictions/{id}/explainer waits for the answer.
- JSON mode (response_format json_object): Groq guarantees valid JSON. The schema
  is checked here, because gpt-oss models may ignore a json_schema format.
- reasoning_effort="low" and a generous token limit: gpt-oss models spend tokens on
  hidden reasoning first; too small a limit returns an empty answer.
- one clear timeout (LLM_TIMEOUT_SECONDS); SDK retries are off so the limit holds.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any

import openai
from openai import AsyncOpenAI

from final_project_mlops.domain.errors import (
    NarratorFailed,
    NarratorTimeout,
    NarratorUnavailable,
)
from final_project_mlops.domain.models import Narration

logger = logging.getLogger(__name__)

# Only Groq has a default model (the course's). Model names change often, so the
# other providers need LLM_MODEL set explicitly.
PROVIDERS: dict[str, dict[str, str]] = {
    "groq": {"base_url": "https://api.groq.com/openai/v1", "model": "openai/gpt-oss-120b",
             "key": "GROQ_API_KEY"},
    "openai": {"base_url": "https://api.openai.com/v1", "model": "", "key": "OPENAI_API_KEY"},
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
               "model": "", "key": "GEMINI_API_KEY"},
    "openrouter": {"base_url": "https://openrouter.ai/api/v1", "model": "", "key": "OPENROUTER_API_KEY"},
}
REASONING_MODELS = ("gpt-oss",)

SYSTEM_PROMPT = """\
You explain one credit-risk (or regression) model prediction to a loan analyst.
You receive a JSON object with the prediction, its most influential features (SHAP
values), and the nearest similar stored predictions. All numbers are already computed.

Rules:
- Use ONLY the given data. Never invent features, values, neighbours or reasons.
- Copy numbers exactly as written in the data (you may round them).
- Refer to neighbours only as "Neighbor 1", "Neighbor 2", ... as named in the data.
- SHAP values show how much a feature pushed THIS model's output; they are not causes.
  Do not say a feature "causes" default.
- The label comes from the model. Do not approve, deny or recommend a decision.
- A probability is a probability: do not call it confidence or certainty.
- "same_inputs_elsewhere" counts stored loans with exactly these inputs. If any of them
  has a known outcome, mention it in the summary (e.g. one of them was charged_off).
- If "neighbors" is empty, say that no similar predictions were available.
- Plain English, no markdown headings.

Return JSON with exactly these keys:
{"summary": "<3-5 sentences: what the model predicted, how confident, and the main factors>",
 "differences": ["<one bullet per neighbour: how its prediction and key features differ>"]}
"""


class GroqNarrator:
    """Narrator port -> chat completion on an OpenAI-compatible API (Groq by default)."""

    def __init__(self, client: Any, model: str, provider: str = "groq", timeout: float = 20.0,
                 max_tokens: int = 2000) -> None:
        self.client = client
        self.model = model
        self.provider = provider
        self.timeout = timeout
        self.max_tokens = max_tokens

    async def narrate(self, context: dict[str, Any]) -> Narration:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(context)},
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.2,
            "max_completion_tokens": self.max_tokens,
            "timeout": self.timeout,
        }
        if any(name in self.model for name in REASONING_MODELS):
            kwargs["reasoning_effort"] = "low"
        started = time.perf_counter()
        try:
            response = await self.client.chat.completions.create(**kwargs)
        except openai.APITimeoutError as error:          # subclass of APIConnectionError: first
            raise NarratorTimeout(
                f"The explanation service did not answer within {self.timeout:.0f} seconds. "
                "Please try again.") from error
        except openai.AuthenticationError as error:
            raise NarratorUnavailable(
                f"The explanation service rejected the API key ({self.provider}). "
                "Check the key in .env.") from error
        except openai.RateLimitError as error:
            raise NarratorFailed(
                "The explanation service is busy (rate limit). Please wait a few seconds "
                "and try again.") from error
        except (openai.APIConnectionError, openai.APIStatusError) as error:
            raise NarratorFailed(
                "The explanation could not be generated. Please try again.") from error

        usage = getattr(response, "usage", None)
        logger.info("llm %s:%s %.2fs tokens in=%s out=%s", self.provider, self.model,
                    time.perf_counter() - started, getattr(usage, "prompt_tokens", "?"),
                    getattr(usage, "completion_tokens", "?"))
        return _parse(_content(response), f"{self.provider}:{self.model}")


class NoNarrator:
    """Narrator used when no API key is configured: answers with a friendly 503."""

    def __init__(self, reason: str) -> None:
        self.reason = reason

    async def narrate(self, context: dict[str, Any]) -> Narration:
        raise NarratorUnavailable(self.reason)


def _content(response: Any) -> str:
    try:
        content = response.choices[0].message.content
    except (AttributeError, IndexError) as error:
        raise NarratorFailed("The explanation service returned no answer. Please try again.") from error
    if not content or not content.strip():
        raise NarratorFailed("The explanation service returned an empty answer. Please try again.")
    return content


# Typographic characters some models emit; replaced so the text is plain and searchable.
_PLAIN = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-",
                        "\u00a0": " ", "\u202f": " ", "\u2009": " "})


def _plain(text: str) -> str:
    return text.translate(_PLAIN)


def _parse(content: str, model: str) -> Narration:
    try:
        data = json.loads(content)
    except json.JSONDecodeError as error:
        raise NarratorFailed("The explanation service returned malformed output. Please try again.") from error
    summary = data.get("summary") if isinstance(data, dict) else None
    differences = data.get("differences", []) if isinstance(data, dict) else None
    if not isinstance(summary, str) or not summary.strip() or not isinstance(differences, list):
        raise NarratorFailed("The explanation service returned output in an unexpected shape. "
                             "Please try again.")
    return Narration(summary=_plain(summary),
                     differences=[_plain(str(d)) for d in differences if str(d).strip()],
                     model=model)


def build_narrator(provider: str, api_key: str | None, model: str | None = None,
                   timeout: float = 20.0) -> GroqNarrator | NoNarrator:
    if provider not in PROVIDERS:
        return NoNarrator(f"LLM_PROVIDER must be one of {sorted(PROVIDERS)}, got {provider!r}")
    settings = PROVIDERS[provider]
    if not api_key:
        return NoNarrator(f"The explanation service is not configured: set {settings['key']} in .env.")
    if not (model or settings["model"]):
        return NoNarrator(f"Set LLM_MODEL in .env for LLM_PROVIDER={provider}.")
    client = AsyncOpenAI(api_key=api_key, base_url=settings["base_url"], timeout=timeout, max_retries=0)
    return GroqNarrator(client, model or settings["model"], provider=provider, timeout=timeout)
