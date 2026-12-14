"""An edge judged UNCLEAR gets a second, better-informed round."""
import asyncio

from adapters.mock_adapters import MockSearchAdapter
from agents.nodes.adversary import AttackQueries
from agents.nodes.causal_planner import PlannerOutput
from agents.nodes.judge import JudgmentOutput
from agents.nodes.supporter import SupportQueries
from agents.nodes.writer import ReportOutline
from config.settings import Settings
from container import Container
from main import run_research


class ScriptedLLM:
    """One edge; the judge says UNCLEAR first, then VERIFIED."""

    def __init__(self):
        self.prompts: dict[str, list[str]] = {}
        self.verdicts = ["UNCLEAR", "VERIFIED"]

    async def generate_structured(self, prompt, schema, system_prompt=None, temperature=0.0):
        self.prompts.setdefault(schema.__name__, []).append(prompt)
        if schema is PlannerOutput:
            return PlannerOutput(
                research_goal="g",
                reasoning="r",
                nodes=[{"id": "a", "label": "Sleep"}, {"id": "b", "label": "Memory", "node_type": "OUTCOME"}],
                edges=[{"source_id": "a", "target_id": "b", "hypothesis": "improves"}],
            )
        if schema is AttackQueries:
            return AttackQueries(queries=["sleep memory null result"], attack_strategy="s")
        if schema is SupportQueries:
            return SupportQueries(queries=["sleep memory study"], search_strategy="s")
        if schema is JudgmentOutput:
            verdict = self.verdicts.pop(0)
            return JudgmentOutput(verdict=verdict, confidence=0.5, reasoning=f"{verdict}: sample sizes too small")
        if schema is ReportOutline:
            return ReportOutline(summary="s", sections=[])
        raise AssertionError(schema)


def test_second_round_uses_first_round_reasoning_and_evidence(tmp_path):
    llm = ScriptedLLM()
    container = Container(Settings(llm_provider="mock", search_provider="mock", output_dir=str(tmp_path)))
    container._llm = llm
    container._searcher = MockSearchAdapter()

    final_state = asyncio.run(run_research("q", container))

    attack_round2 = llm.prompts["AttackQueries"][1]
    support_round2 = llm.prompts["SupportQueries"][1]
    judge_round1, judge_round2 = llm.prompts["JudgmentOutput"]
    assert "UNCLEAR: sample sizes too small" in attack_round2
    assert "could not settle this link" in attack_round2
    assert "INVESTIGATING" not in attack_round2
    assert "UNCLEAR: sample sizes too small" in support_round2
    assert "UNCLEAR" not in llm.prompts["AttackQueries"][0]
    # round-1 sources are still in front of the judge in round 2
    first_url = judge_round1.split('url="')[1].split('"')[0]
    assert first_url in judge_round2
    assert final_state["final_report"].verification_status == "VERIFIED"
