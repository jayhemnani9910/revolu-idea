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
