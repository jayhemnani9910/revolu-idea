"""DuckDuckGo adapter fallbacks, with no network."""
import asyncio
import time
from types import SimpleNamespace

import wikipedia

from adapters.duckduckgo_adapter import DuckDuckGoSearchAdapter


class EmptyDDGS:
    def text(self, **kwargs):
        return []


def test_wikipedia_fallback_does_not_block_event_loop(monkeypatch):
    def slow_search(query, results=1):
        time.sleep(0.3)  # stands in for a blocking HTTP call
        return ["Startup company"]

    page = SimpleNamespace(url="https://en.wikipedia.org/wiki/Startup_company", title="Startup company", summary="text")
    monkeypatch.setattr(wikipedia, "search", slow_search)
    monkeypatch.setattr(wikipedia, "page", lambda title, auto_suggest=False: page)

    adapter = DuckDuckGoSearchAdapter(delay=0)
    adapter._ddgs = EmptyDDGS()

    async def run():
        ticks = 0

        async def ticker():
            nonlocal ticks
            while True:
                await asyncio.sleep(0.02)
                ticks += 1

        task = asyncio.create_task(ticker())
        citations = await adapter.search("startups fail")
        task.cancel()
        return citations, ticks

    citations, ticks = asyncio.run(run())

    assert [c.url for c in citations] == [page.url]
    assert ticks >= 5
