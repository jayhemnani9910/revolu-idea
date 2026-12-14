"""Query and judge prompts carry the user's question, not just short node labels."""
import asyncio

from adapters.mock_adapters import MockSearchAdapter
from agents.nodes.adversary import AdversarialResearcherNode, AttackQueries
from agents.nodes.judge import DialecticalJudgeNode, JudgmentOutput
from agents.nodes.supporter import SupporterResearcherNode, SupportQueries
from agents.state import create_initial_state
from domain.causal_models import CausalEdge, CausalGraph, CausalNode
from domain.models import Citation, Evidence


class RecordingLLM:
    def __init__(self):
        self.prompts: list[str] = []

    async def generate_structured(self, prompt, schema, system_prompt=None, temperature=0.0):
        self.prompts.append(prompt)
        if schema is AttackQueries:
            return AttackQueries(queries=["q"], attack_strategy="s")
        if schema is SupportQueries:
            return SupportQueries(queries=["q"], search_strategy="s")
        return JudgmentOutput(verdict="UNCLEAR", confidence=0.3, reasoning="r")


def _state():
    graph = CausalGraph(root_query="Why did SVB fail in 2023?")
    graph.add_node(CausalNode(id="rates", label="Interest Rates", description="Fed hikes in 2022-2023"))
    graph.add_node(CausalNode(id="losses", label="Bond Losses", description="Unrealised losses on SVB's bond book"))
    edge = CausalEdge(source_id="rates", target_id="losses", hypothesis="cause")
    graph.add_edge(edge)
    state = create_initial_state("Why did SVB fail in 2023?")
    ev = [
        Evidence(content="x", source=Citation(url=f"https://e{i}.org", title="t", snippet="x"), supports_hypothesis=True)
        for i in range(2)
    ]
    state.update(causal_graph=graph, focus_edge=edge, research_goal="Explain SVB's 2023 collapse", supporting_evidence=ev)
    return state


def test_query_and_judge_prompts_include_question_goal_and_descriptions():
    llm = RecordingLLM()
    state = _state()
    search = MockSearchAdapter()

    asyncio.run(AdversarialResearcherNode(llm, search)(state))
    asyncio.run(SupporterResearcherNode(llm, search)(state))
    asyncio.run(DialecticalJudgeNode(llm)(state))

    assert len(llm.prompts) == 3
    for prompt in llm.prompts:
        assert "QUESTION: Why did SVB fail in 2023?" in prompt
        assert "RESEARCH GOAL: Explain SVB's 2023 collapse" in prompt
        assert "Bond Losses: Unrealised losses on SVB's bond book" in prompt
