"""Exa adapter against the installed exa_py, with the HTTP call stubbed out."""
import asyncio

import pytest

from adapters.exa_adapter import ExaSearchAdapter


@pytest.fixture
def adapter(monkeypatch):
    adapter = ExaSearchAdapter(api_key="test")
    sent: list[dict] = []

    def fake_request(endpoint, data=None, *args, **kwargs):
        sent.append(data)
        return {
            "requestId": "r",
            "results": [
                {"id": "1", "url": "https://example.org/a", "title": "A", "text": "body " * 150, "score": 0.9}
            ],
        }

    monkeypatch.setattr(adapter.client, "request", fake_request)
    adapter.sent = sent
    return adapter


@pytest.mark.parametrize("method", ["search", "search_academic", "search_news"])
def test_exa_methods_build_valid_requests(adapter, method):
    citations = asyncio.run(getattr(adapter, method)("query", max_results=1))

    assert [c.url for c in citations] == ["https://example.org/a"]
    assert len(citations[0].snippet) == 750  # kept whole, adapters cut at 1000
    assert adapter.sent[0]["contents"]["text"] == {"maxCharacters": 1000}
