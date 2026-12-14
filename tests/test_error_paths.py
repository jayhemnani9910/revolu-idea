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


class OpposingSearchDown:
    """Answers the supporting team's queries, fails the opposing team's."""

    def __init__(self):
        from adapters.mock_adapters import MockSearchAdapter

        self.mock = MockSearchAdapter()

    async def search(self, query, max_results=5):
        if "contradict" in query or "no correlation" in query or "confound" in query or "without" in query:
            raise ConnectionError("rate limited")
        return await self.mock.search(query, max_results)

    async def search_academic(self, query, max_results=5):
        return await self.search(query, max_results)


def test_one_sided_search_failure_keeps_edges_unclear(tmp_path):
    class NoQueryLLM:
        """Planner and writer come from the mock; query generation fails, so the
        nodes use their fixed fallback queries, which tell the teams apart."""

        def __init__(self):
            from adapters.mock_adapters import MockLLMAdapter

            self.mock = MockLLMAdapter()

        async def generate_structured(self, prompt, schema, system_prompt=None, temperature=0.0):
            if schema.__name__ in ("AttackQueries", "SupportQueries", "JudgmentOutput"):
                raise RuntimeError("not used")
            return await self.mock.generate_structured(prompt, schema, system_prompt, temperature)

    container = Container(Settings(llm_provider="mock", search_provider="mock", output_dir=str(tmp_path)))
    container._llm = NoQueryLLM()
    container._searcher = OpposingSearchDown()

    final_state = asyncio.run(run_research("Why do startups fail?", container))

    report = final_state["final_report"]
    edges = next(s for s in report.sections if s.title == "Detailed Causal Findings").findings
    assert edges and all(f.verdict == "UNVERIFIED" for f in edges)
    assert all("opposing search failed" in f.reasoning for f in edges)


def test_supporter_keeps_results_when_academic_top_up_fails():
    from agents.nodes.supporter import SupporterResearcherNode
    from domain.causal_models import CausalEdge
    from domain.models import Citation

    class HalfDownSearch:
        async def search(self, query, max_results=5):
            return [Citation(url="https://a.org/x", title="t", snippet="s")]

        async def search_academic(self, query, max_results=5):
            raise ConnectionError("down")

    node = SupporterResearcherNode(llm=None, searcher=HalfDownSearch())
    edge = CausalEdge(source_id="a", target_id="b", hypothesis="h")

    evidence = asyncio.run(node._search_and_process("q", edge))

    assert [ev.source.url for ev in evidence] == ["https://a.org/x"]
