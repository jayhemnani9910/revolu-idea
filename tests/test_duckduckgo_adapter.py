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


def test_parallel_searches_hit_ddg_one_at_a_time():
    class SlowDDGS:
        def __init__(self):
            self.in_flight = 0
            self.max_in_flight = 0

        def text(self, **kwargs):
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            time.sleep(0.05)
            self.in_flight -= 1
            return [{"href": "https://a.org", "title": "t", "body": "b"}]

    adapter = DuckDuckGoSearchAdapter(delay=0)
    adapter._ddgs = SlowDDGS()

    async def run():
        await asyncio.gather(adapter.search("one"), adapter.search("two"), adapter.search("three"))

    asyncio.run(run())

    assert adapter._ddgs.max_in_flight == 1


def test_academic_search_has_no_general_fallbacks(monkeypatch):
    calls: list[str] = []

    class CountingEmptyDDGS:
        def text(self, **kwargs):
            calls.append(kwargs["query"])
            return []

    monkeypatch.setattr(wikipedia, "search", lambda *a, **k: (_ for _ in ()).throw(AssertionError("wikipedia called")))
    adapter = DuckDuckGoSearchAdapter(delay=0)
    adapter._ddgs = CountingEmptyDDGS()

    assert asyncio.run(adapter.search_academic("sleep memory")) == []
    assert len(calls) == 1


def test_no_results_from_ddgs_is_an_empty_search_not_an_error(monkeypatch):
    from ddgs.exceptions import DDGSException

    class NoHitsDDGS:
        def text(self, **kwargs):
            raise DDGSException("No results found.")

    page = SimpleNamespace(url="https://en.wikipedia.org/wiki/X", title="X", summary="s")
    monkeypatch.setattr(wikipedia, "search", lambda query, results=1: ["X"])
    monkeypatch.setattr(wikipedia, "page", lambda title, auto_suggest=False: page)
    adapter = DuckDuckGoSearchAdapter(delay=0)
    adapter._ddgs = NoHitsDDGS()

    # falls through to the Wikipedia fallback instead of failing
    assert [c.url for c in asyncio.run(adapter.search("some niche query"))] == [page.url]
    assert asyncio.run(adapter.search_academic("some niche query")) == []


def test_search_raises_after_all_retries_fail(monkeypatch):
    import pytest

    from domain.exceptions import AdapterError

    class BrokenDDGS:
        def text(self, **kwargs):
            raise RuntimeError("202 Ratelimit")

    sleeps: list[float] = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    adapter = DuckDuckGoSearchAdapter(max_retries=3, delay=0)
    adapter._ddgs = BrokenDDGS()
    monkeypatch.setattr("adapters.duckduckgo_adapter.asyncio.sleep", fake_sleep)

    with pytest.raises(AdapterError):
        asyncio.run(adapter.search("q"))
    assert [s for s in sleeps if s] == [2, 4]  # backoff waits; none after the last attempt
