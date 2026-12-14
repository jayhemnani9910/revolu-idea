"""Causal planner: turning loose LLM JSON into a graph."""
import asyncio

from agents.nodes.causal_planner import CausalPlannerNode, PlannerOutput
from agents.state import create_initial_state


class JsonLLM:
    """Validates a raw dict against the schema, like the real adapter does."""

    def __init__(self, raw: dict):
        self.raw = raw

    async def generate_structured(self, prompt, schema, system_prompt=None, temperature=0.0):
        return schema(**self.raw)


def test_planner_accepts_loose_node_types_and_edge_keys():
    raw = {
        "research_goal": "g",
        "reasoning": "r",
        "nodes": [
            {"id": "a", "label": "A", "node_type": "variable"},
            {"id": "b", "label": "B", "node_type": "CAUSE"},
            {"id": "c", "label": "C", "node_type": "Outcome"},
        ],
        "edges": [
            {"from": "a", "to": "b", "hypothesis": "raises"},
            {"source": "b", "target": "c", "hypothesis": "lowers"},
            {"source_id": "a", "target_id": "c"},
        ],
    }

    result = asyncio.run(CausalPlannerNode(JsonLLM(raw))(create_initial_state("q")))

    graph = result["causal_graph"]
    assert "error" not in result
    assert [n.node_type for n in graph.nodes] == ["VARIABLE", "VARIABLE", "OUTCOME"]
    assert [(e.source_id, e.target_id) for e in graph.edges] == [("a", "b"), ("b", "c"), ("a", "c")]


def test_planner_schema_tells_the_llm_the_field_names():
    schema = PlannerOutput.model_json_schema()
    defs = schema["$defs"]

    assert {"id", "label", "node_type"} <= set(defs["PlannerNode"]["properties"])
    assert {"source_id", "target_id", "hypothesis"} <= set(defs["PlannerEdge"]["properties"])
