import io
import json
from pathlib import Path

import pytest

from audiobook_creator.core.privacy import PrivacyError
from audiobook_creator.process import llm as llm_pkg
from audiobook_creator.process.llm import openrouter_client
from audiobook_creator.process.llm.base import LLMError


class _FakeHTTP:
    def __init__(self, body: dict | None = None):
        self.requests = []
        self.body = body or {"choices": [{"message": {"content": "router answer"}}]}

    def __call__(self, req, timeout=None):
        self.requests.append(req)
        return io.BytesIO(json.dumps(self.body).encode())


@pytest.fixture
def api_key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")


def test_complete_posts_to_openrouter(monkeypatch, api_key):
    fake = _FakeHTTP()
    monkeypatch.setattr(openrouter_client.request, "urlopen", fake)
    client = openrouter_client.OpenRouterClient()
    assert client.complete("hello", system="be terse") == "router answer"
    req = fake.requests[-1]
    assert req.full_url == "https://openrouter.ai/api/v1/chat/completions"
    assert req.headers["Authorization"] == "Bearer sk-or-test"
    payload = json.loads(req.data)
    assert payload["model"] == "deepseek/deepseek-v4.1-flash"
    assert payload["messages"][0] == {"role": "system", "content": "be terse"}
    assert payload["reasoning"] == {"effort": "low"}


def test_request_carries_nothing_that_identifies_the_user(monkeypatch, api_key):
    """No app-attribution headers: the only things sent are the key and the prompt."""
    fake = _FakeHTTP()
    monkeypatch.setattr(openrouter_client.request, "urlopen", fake)
    openrouter_client.OpenRouterClient().complete("x")
    assert {k.lower() for k in fake.requests[-1].headers} == {"content-type", "authorization"}


def test_no_key_raises(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(LLMError, match="OPENROUTER_API_KEY"):
        openrouter_client.OpenRouterClient()


def test_model_and_reasoning_env_overrides(monkeypatch, api_key):
    fake = _FakeHTTP()
    monkeypatch.setattr(openrouter_client.request, "urlopen", fake)
    monkeypatch.setenv("ABC_OPENROUTER_MODEL", "mistralai/mistral-5-flash")
    monkeypatch.setenv("ABC_OPENROUTER_REASONING", "off")
    client = openrouter_client.OpenRouterClient()
    assert client.model == "mistralai/mistral-5-flash"  # the response cache keys on this
    client.complete("x")
    payload = json.loads(fake.requests[-1].data)
    assert payload["model"] == "mistralai/mistral-5-flash"
    assert "reasoning" not in payload


def test_describe_image_sends_data_uri(monkeypatch, api_key, tmp_path: Path):
    fake = _FakeHTTP()
    monkeypatch.setattr(openrouter_client.request, "urlopen", fake)
    png = tmp_path / "fig.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\nfakebytes")
    assert openrouter_client.OpenRouterClient().describe_image(png, "describe")
    blocks = json.loads(fake.requests[-1].data)["messages"][0]["content"]
    assert blocks[0]["image_url"]["url"].startswith("data:image/png;base64,")


def test_upstream_error_object_is_reported(monkeypatch, api_key):
    """OpenRouter relays provider failures as a 200 with an error object and no choices."""
    fake = _FakeHTTP({"error": {"code": 402, "message": "Insufficient credits"}})
    monkeypatch.setattr(openrouter_client.request, "urlopen", fake)
    with pytest.raises(LLMError, match="Insufficient credits"):
        openrouter_client.OpenRouterClient().complete("x")


@pytest.mark.parametrize("content", [None, ""])
def test_budget_spent_on_reasoning_says_so(monkeypatch, api_key, content):
    fake = _FakeHTTP({"choices": [{"finish_reason": "length", "message": {"content": content}}]})
    monkeypatch.setattr(openrouter_client.request, "urlopen", fake)
    with pytest.raises(LLMError, match="reasoning"):
        openrouter_client.OpenRouterClient().complete("x", max_tokens=64)


def test_non_json_body_raises_llm_error(monkeypatch, api_key):
    monkeypatch.setattr(
        openrouter_client.request, "urlopen", lambda req, timeout=None: io.BytesIO(b"<html>")
    )
    with pytest.raises(LLMError, match="OpenRouter call failed"):
        openrouter_client.OpenRouterClient().complete("x")


def test_registered_as_an_opt_in_network_provider(monkeypatch, api_key):
    client = llm_pkg.resolve_llm(local_only=False, use_llm=True, provider="openrouter")
    assert client is not None and client.name == "openrouter"
    with pytest.raises(PrivacyError):
        llm_pkg.resolve_llm(local_only=True, use_llm=True, provider="openrouter")


def test_never_chosen_implicitly(monkeypatch, api_key):
    """A key in the environment is not consent: with no --llm the default stays local."""
    monkeypatch.delenv("ABC_LLM", raising=False)
    assert llm_pkg._candidates(None) == ["ollama"]


@pytest.mark.llm_live
def test_live_complete_smoke():
    out = openrouter_client.OpenRouterClient().complete("Reply with exactly: pong")
    assert "pong" in out.lower()
