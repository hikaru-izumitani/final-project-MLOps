"""GroqNarrator with a fake AsyncOpenAI client: what is sent, and how every failure
becomes a friendly domain error. Real openai exception classes, no network."""
import json
from types import SimpleNamespace

import httpx
import openai
import pytest

from final_project_mlops.adapters.llm_gateway import (
    SYSTEM_PROMPT,
    GroqNarrator,
    NoNarrator,
    build_narrator,
)
from final_project_mlops.domain.errors import (
    NarratorFailed,
    NarratorTimeout,
    NarratorUnavailable,
)

pytestmark = pytest.mark.anyio
CONTEXT = {"prediction": {"label": "paid_in_full", "probability_of_charged_off": "38.2%"}, "neighbors": []}
REQUEST = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")


@pytest.fixture
def anyio_backend():
    return "asyncio"


def reply(content, prompt_tokens=120, completion_tokens=80):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
    )


class FakeClient:
    def __init__(self, outcome):
        self.outcome, self.calls = outcome, []
        self.chat = SimpleNamespace(completions=self)

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


GOOD = json.dumps({"summary": "The model predicts paid_in_full.", "differences": ["Neighbor 1 ...", " "]})


async def test_request_and_parsed_answer():
    client = FakeClient(reply(GOOD))
    narration = await GroqNarrator(client, "openai/gpt-oss-120b", timeout=12).narrate(CONTEXT)
    assert narration.summary == "The model predicts paid_in_full."
    assert narration.differences == ["Neighbor 1 ..."]                      # blank bullet dropped
    assert narration.model == "groq:openai/gpt-oss-120b"

    [sent] = client.calls
    assert sent["model"] == "openai/gpt-oss-120b"
    assert sent["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert json.loads(sent["messages"][1]["content"]) == CONTEXT           # only the grounded data
    assert sent["response_format"] == {"type": "json_object"}
    assert sent["reasoning_effort"] == "low"                                # gpt-oss: reasoning model
    assert sent["timeout"] == 12 and sent["max_completion_tokens"] >= 1000
    assert sent["temperature"] <= 0.3


async def test_non_reasoning_model_gets_no_reasoning_effort():
    client = FakeClient(reply(GOOD))
    await GroqNarrator(client, "llama-3.3-70b-versatile").narrate(CONTEXT)
    assert "reasoning_effort" not in client.calls[0]


def test_prompt_forbids_invention_causation_and_decisions():
    for rule in ("Never invent", "Copy numbers exactly", '"Neighbor 1"', "not causes",
                 "Do not approve, deny or recommend"):
        assert rule in SYSTEM_PROMPT


@pytest.mark.parametrize("error, expected, message", [
    (openai.APITimeoutError(request=REQUEST), NarratorTimeout, "did not answer within 20 seconds"),
    (openai.AuthenticationError("bad key", response=httpx.Response(401, request=REQUEST), body=None),
     NarratorUnavailable, "rejected the API key"),
    (openai.RateLimitError("slow down", response=httpx.Response(429, request=REQUEST), body=None),
     NarratorFailed, "rate limit"),
    (openai.APIConnectionError(request=REQUEST), NarratorFailed, "could not be generated"),
    (openai.InternalServerError("boom", response=httpx.Response(500, request=REQUEST), body=None),
     NarratorFailed, "could not be generated"),
])
async def test_api_errors_become_friendly_domain_errors(error, expected, message):
    with pytest.raises(expected, match=message):
        await GroqNarrator(FakeClient(error), "openai/gpt-oss-120b", timeout=20).narrate(CONTEXT)


@pytest.mark.parametrize("response, message", [
    (reply(""), "empty answer"),
    (reply(None), "empty answer"),
    (SimpleNamespace(choices=[], usage=None), "no answer"),
    (reply("not json"), "malformed output"),
    (reply(json.dumps({"summary": ""})), "unexpected shape"),
    (reply(json.dumps({"summary": "ok", "differences": "not a list"})), "unexpected shape"),
    (reply(json.dumps(["a list"])), "unexpected shape"),
])
async def test_bad_answers_are_narrator_failed(response, message):
    with pytest.raises(NarratorFailed, match=message):
        await GroqNarrator(FakeClient(response), "m").narrate(CONTEXT)


# ---------- configuration ----------
def test_build_groq_narrator_with_defaults():
    narrator = build_narrator("groq", "gsk_test", timeout=15)
    assert isinstance(narrator, GroqNarrator)
    assert (narrator.model, narrator.provider, narrator.timeout) == ("openai/gpt-oss-120b", "groq", 15)
    assert str(narrator.client.base_url).startswith("https://api.groq.com/openai/v1")
    assert narrator.client.max_retries == 0                                 # the timeout is the limit


@pytest.mark.parametrize("provider, key, model, reason", [
    ("groq", None, None, "set GROQ_API_KEY"),
    ("openai", "sk", None, "Set LLM_MODEL"),                                # no guessed model names
    ("claude", "k", None, "LLM_PROVIDER must be one of"),
])
async def test_unconfigured_narrator_answers_503(provider, key, model, reason):
    narrator = build_narrator(provider, key, model)
    assert isinstance(narrator, NoNarrator)
    with pytest.raises(NarratorUnavailable, match=reason):
        await narrator.narrate(CONTEXT)


def test_other_provider_with_explicit_model():
    narrator = build_narrator("openrouter", "k", model="some/model")
    assert isinstance(narrator, GroqNarrator) and narrator.model == "some/model"


async def test_typographic_hyphens_and_spaces_become_plain():
    """gpt-oss wrote "charged‑off" (non-breaking hyphen) in a live answer."""
    content = json.dumps({"summary": "charged‑off at 22.8 %", "differences": ["low‐doc loan"]})
    narration = await GroqNarrator(FakeClient(reply(content)), "m").narrate(CONTEXT)
    assert narration.summary == "charged-off at 22.8 %"
    assert narration.differences == ["low-doc loan"]


def test_prompt_covers_probability_wording_and_identical_inputs():
    assert "do not call it confidence or certainty" in SYSTEM_PROMPT
    assert "same_inputs_elsewhere" in SYSTEM_PROMPT
