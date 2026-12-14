"""Writer node: what it sends to the LLM and what ends up in the report."""
import asyncio

from agents.nodes.writer import ReportOutline, WriterNode
from agents.state import create_initial_state
from domain.causal_models import CausalEdge, CausalGraph, CausalNode


class RecordingLLM:
    """Returns a fixed outline and keeps the prompts it was given."""

    def __init__(self):
        self.prompts: list[str] = []

    async def generate_structured(self, prompt, schema, system_prompt=None, temperature=0.0):
        self.prompts.append(prompt)
        return ReportOutline(summary="summary", sections=[])


def _graph() -> CausalGraph:
    graph = CausalGraph(root_query="q")
    for node_id in ("a", "b", "c"):
        graph.add_node(CausalNode(id=node_id, label=f"Label {node_id.upper()}"))
    graph.add_edge(CausalEdge(source_id="a", target_id="b", hypothesis="raises", status="VERIFIED"))
    graph.add_edge(CausalEdge(source_id="b", target_id="c", hypothesis="lowers", status="FALSIFIED"))
    return graph


def test_writer_prompt_includes_falsified_edges():
    llm = RecordingLLM()
    state = create_initial_state("q")
    state["causal_graph"] = _graph()

    asyncio.run(WriterNode(llm)(state))

    prompt = llm.prompts[0]
    assert "Label A -> Label B: VERIFIED" in prompt
    assert "Label B -> Label C: FALSIFIED" in prompt
