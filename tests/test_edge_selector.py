import asyncio
from uuid import UUID

import pytest

from agents.nodes.edge_selector import EdgeSelectorNode
from domain.causal_models import CausalEdge, CausalGraph, CausalNode


def _select(*edges: CausalEdge) -> UUID | None:
    graph = CausalGraph(
        nodes=[
            CausalNode(id="a", label="A"),
            CausalNode(id="b", label="B"),
            CausalNode(id="out", label="Outcome", node_type="OUTCOME"),
        ],
        edges=list(edges),
    )
    selector = EdgeSelectorNode(max_investigations_per_edge=3)
    result = asyncio.run(selector({"causal_graph": graph}))
    return result["focus_edge_id"]


@pytest.mark.parametrize(
    ("status", "count"),
    [("VERIFIED", 1), ("FALSIFIED", 1), ("PROPOSED", 3), ("UNCLEAR", 4)],
)
def test_excludes_resolved_or_exhausted_edges(status: str, count: int) -> None:
    edge = CausalEdge(
        source_id="a",
        target_id="b",
        hypothesis="affects",
        status=status,
        investigation_count=count,
    )
    assert _select(edge) is None


def test_proposed_beats_unclear_despite_outcome_bonus_and_prior_attempts() -> None:
    proposed = CausalEdge(
        source_id="a",
        target_id="b",
        hypothesis="affects",
        status="PROPOSED",
        investigation_count=2,
    )
    unclear = CausalEdge(
        source_id="b", target_id="out", hypothesis="affects", status="UNCLEAR"
    )
    assert _select(unclear, proposed) == proposed.id


def test_outcome_bonus_breaks_ties_between_proposed_edges() -> None:
    variable = CausalEdge(source_id="a", target_id="b", hypothesis="affects")
    outcome = CausalEdge(source_id="b", target_id="out", hypothesis="affects")
    assert _select(variable, outcome) == outcome.id
