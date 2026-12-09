"""Offline tests for app.llm: a fake client replaces Gemini, so no API call and no quota used."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app import llm
from app.settings import get_settings


class _FakeModels:
    def __init__(self, failures: int = 0, code: int = 429) -> None:
        self.calls = 0
        self.failures = failures
        self.code = code

    def generate_content(self, model, contents, config):
        from google.genai import errors

        self.calls += 1
        if self.calls <= self.failures:
            raise errors.ClientError(self.code, {"error": {"message": "fake", "status": "FAKE"}})
        usage = SimpleNamespace(prompt_token_count=1000, candidates_token_count=200, thoughts_token_count=100)
        return SimpleNamespace(text='{"intent": "card_arrival"}', usage_metadata=usage)


@pytest.fixture
def fake_client(monkeypatch):
    def install(**kwargs) -> _FakeModels:
        models = _FakeModels(**kwargs)
        monkeypatch.setattr(llm, "_client", lambda: SimpleNamespace(models=models))
        monkeypatch.setattr(llm, "RETRY_DELAYS_S", (0, 0, 0))
        return models
    return install


def test_call_llm_returns_text_usage_and_cost(fake_client) -> None:
    fake_client()
    resp = llm.call_llm("hello", json_schema={"type": "object"})
    price = get_settings().llm.price_usd_per_million_tokens
    assert resp.text == '{"intent": "card_arrival"}'
    assert resp.usage.input_tokens == 1000 and resp.usage.thinking_tokens == 100
    # thinking tokens are billed as output tokens
    assert resp.cost_usd == pytest.approx((1000 * price.input + 300 * price.output) / 1e6)


def test_call_llm_retries_rate_limits(fake_client) -> None:
    models = fake_client(failures=2, code=429)
    assert llm.call_llm("hello").text
    assert models.calls == 3


def test_call_llm_does_not_retry_client_errors(fake_client) -> None:
    models = fake_client(failures=1, code=400)
    with pytest.raises(llm.LLMError):
        llm.call_llm("hello")
    assert models.calls == 1
