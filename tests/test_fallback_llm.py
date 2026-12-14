"""Model-pool fallback across OpenAI-compatible adapters, with no network."""
import asyncio

import httpx
from tenacity import wait_none

from adapters.fallback_llm_adapter import FallbackLLMAdapter
from adapters.openai_compatible_adapter import OpenAICompatibleAdapter


def _adapter(model: str) -> OpenAICompatibleAdapter:
    return OpenAICompatibleAdapter(api_key="k", model_name=model, base_url="https://llm.test/v1")


def test_falls_back_to_next_model_after_retries(monkeypatch, capsys):
    monkeypatch.setattr(OpenAICompatibleAdapter.generate.retry, "wait", wait_none())

    request = httpx.Request("POST", "https://llm.test/v1/chat/completions")
    rate_limited = httpx.HTTPStatusError(
        "429", request=request, response=httpx.Response(429, request=request, text="rate limit")
    )

    async def fake_chat(self, *, messages, temperature, response_format=None):
        if self.model_name == "first":
            raise rate_limited
        return "ok from second"

    monkeypatch.setattr(OpenAICompatibleAdapter, "_chat_completion", fake_chat)

    llm = FallbackLLMAdapter([_adapter("first"), _adapter("second")])

    assert asyncio.run(llm.generate("hi")) == "ok from second"
    assert "LLM fallback: using api/second" in capsys.readouterr().out


def _status_error(code: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://llm.test/v1/chat/completions")
    return httpx.HTTPStatusError(str(code), request=request, response=httpx.Response(code, request=request, text="x"))


def test_bad_key_is_not_retried(monkeypatch):
    import pytest

    from domain.exceptions import AdapterError

    monkeypatch.setattr(OpenAICompatibleAdapter.generate.retry, "wait", wait_none())
    calls: list[str] = []

    async def fake_chat(self, *, messages, temperature, response_format=None):
        calls.append(self.model_name)
        raise _status_error(401)

    monkeypatch.setattr(OpenAICompatibleAdapter, "_chat_completion", fake_chat)

    with pytest.raises(AdapterError):
        asyncio.run(_adapter("only").generate("hi"))
    assert calls == ["only"]


def test_unknown_model_moves_to_next_model_after_one_try(monkeypatch):
    monkeypatch.setattr(OpenAICompatibleAdapter.generate.retry, "wait", wait_none())
    calls: list[str] = []

    async def fake_chat(self, *, messages, temperature, response_format=None):
        calls.append(self.model_name)
        if self.model_name == "gone":
            raise _status_error(404)
        return "ok"

    monkeypatch.setattr(OpenAICompatibleAdapter, "_chat_completion", fake_chat)

    assert asyncio.run(FallbackLLMAdapter([_adapter("gone"), _adapter("live")]).generate("hi")) == "ok"
    assert calls == ["gone", "live"]


def test_base_url_keeps_explicit_paths():
    normalize = OpenAICompatibleAdapter._normalize_base_url
    assert normalize("https://api.deepseek.com") == "https://api.deepseek.com/v1"
    assert normalize("https://api.groq.com/openai/v1/") == "https://api.groq.com/openai/v1"
    assert normalize("https://api.groq.com/openai") == "https://api.groq.com/openai/v1"
    assert normalize("https://openrouter.ai/api") == "https://openrouter.ai/api/v1"
    assert normalize("https://open.bigmodel.cn/api/paas/v4") == "https://open.bigmodel.cn/api/paas/v4"
    assert (
        normalize("https://generativelanguage.googleapis.com/v1beta/openai")
        == "https://generativelanguage.googleapis.com/v1beta/openai"
    )
