"""CausalGraph helpers."""
from domain.causal_models import CausalEdge, CausalGraph, CausalNode


def test_mermaid_uses_safe_ids_and_quoted_labels():
    graph = CausalGraph()
    graph.add_node(CausalNode(id="Burn Rate", label='High "burn" (rate)', node_type="OUTCOME"))
    graph.add_node(CausalNode(id="pmf", label="PMF [lack]"))
    graph.add_edge(CausalEdge(source_id="pmf", target_id="Burn Rate", hypothesis="raises", status="UNCLEAR"))

    assert graph.to_mermaid().splitlines() == [
        "graph TD",
        '    n0(("High #quot;burn#quot; (rate)"))',
        '    n1["PMF [lack]"]',
        '    n1 -.->|"raises (unclear)"| n0',
    ]
