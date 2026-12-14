"""Long runs: many edges, high MAX_RECURSION_DEPTH."""
import asyncio

from agents.nodes.causal_planner import PlannerOutput
from agents.nodes.writer import ReportOutline
from config.settings import Settings
from container import Container
from main import run_research


class ManyEdgesLLM:
    """Plans a wide DAG; every other call fails so nodes use their fallbacks."""

    async def generate_structured(self, prompt, schema, system_prompt=None, temperature=0.0):
        if schema is PlannerOutput:
            ids = [f"n{i}" for i in range(12)]
            nodes = [{"id": i, "label": i} for i in ids]
            edges = [
                {"source_id": a, "target_id": b, "hypothesis": "affects"}
                for k, a in enumerate(ids)
                for b in ids[k + 1 : k + 3]
            ]
            return PlannerOutput(research_goal="g", nodes=nodes, edges=edges, reasoning="r")
        if schema is ReportOutline:
            return ReportOutline(summary="s", sections=[])
        raise RuntimeError("not needed")


class EmptySearch:
    async def search(self, query, max_results=5):
        return []

    async def search_academic(self, query, max_results=5):
        return []


def test_high_depth_run_finishes(tmp_path):
    settings = Settings(
        llm_provider="mock",
        search_provider="mock",
        output_dir=str(tmp_path),
        max_recursion_depth=40,
    )
    container = Container(settings)
    container._llm = ManyEdgesLLM()
    container._searcher = EmptySearch()

    final_state = asyncio.run(run_research("q", container))

    assert final_state["final_report"] is not None
