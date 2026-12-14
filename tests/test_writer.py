"""Writer node: what it sends to the LLM and what ends up in the report."""
import asyncio

from agents.nodes.writer import ReportOutline, SectionContent, WriterNode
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


def test_detailed_findings_list_sources_with_links():
    from domain.models import Citation, Evidence

    graph = _graph()
    edge = graph.get_edge("a", "b")
    for i, score in enumerate((0.4, 0.9, 0.9)):
        edge.add_evidence(
            Evidence(
                content=f"text {i}",
                source=Citation(url=f"https://src{min(i, 1)}.org/p", title=f"Paper [{i}]", snippet="s"),
                supports_hypothesis=True,
                relevance_score=score,
            )
        )

    section = WriterNode(RecordingLLM())._build_detailed_findings_section(graph)

    assert "**Found by the supporting search:**" in section.content
    assert "- [Paper (1)](https://src1.org/p) (src1.org, credibility 0.5)" in section.content
    assert section.content.count("https://src1.org/p") == 1  # same URL listed once
    assert "https://src0.org/p" in section.content
    assert section.findings[0].supporting_evidence[0].source.url == "https://src1.org/p"


def test_report_includes_mermaid_causal_graph():
    llm = RecordingLLM()
    state = create_initial_state("q")
    state["causal_graph"] = _graph()

    report = asyncio.run(WriterNode(llm)(state))["final_report"]
    markdown = report.to_markdown()

    assert "## Causal Graph" in markdown
    assert "```mermaid\ngraph TD\n" in markdown
    assert 'n1 -.-x|"lowers (falsified)"| n2' in markdown


def test_key_point_takes_verdict_of_the_edge_it_names():
    graph = _graph()
    section = SectionContent(
        title="t",
        content="c",
        key_points=["Label B lowers Label C", "Label A matters"],
    )

    findings = WriterNode(RecordingLLM())._extract_findings(section, graph)

    assert findings[0].verdict == "FALSIFIED"
    assert findings[1].verdict == "UNVERIFIED"  # names only one end of an edge
