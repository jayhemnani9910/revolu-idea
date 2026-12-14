"""What happens when the LLM is down."""
import asyncio
import re

from config.settings import Settings
from container import Container
from main import run_research


class DownLLM:
    async def generate_structured(self, *args, **kwargs):
        raise RuntimeError("provider unavailable")


def test_planner_failure_gives_no_report(tmp_path):
    container = Container(Settings(llm_provider="mock", search_provider="mock", output_dir=str(tmp_path)))
    container._llm = DownLLM()

    final_state = asyncio.run(run_research("q", container))

    assert not (final_state or {}).get("final_report")


class DownSearch:
    async def search(self, query, max_results=5):
        raise ConnectionError("search provider down")

    async def search_academic(self, query, max_results=5):
        raise ConnectionError("search provider down")


def test_failed_searches_show_in_the_report(tmp_path):
    container = Container(Settings(llm_provider="mock", search_provider="mock", output_dir=str(tmp_path)))
    container._searcher = DownSearch()

    final_state = asyncio.run(run_research("Why do startups fail?", container))

    markdown = final_state["final_report"].to_markdown()
    searches, failed = re.search(r"Searches run: (\d+), failed: (\d+)", markdown).groups()
    assert int(searches) > 0 and failed == searches
    assert "verdicts rest on less than planned" in markdown
