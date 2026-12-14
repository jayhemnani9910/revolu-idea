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
    verified, falsified = prompt.split("=== FALSIFIED")
    assert "Label A raises Label B" in verified
    assert "Label B lowers Label C" in falsified.split("=== UNCLEAR")[0]


def test_writer_prompt_has_reasoning_sources_and_untested_edges():
    from domain.models import Citation, Evidence

    graph = _graph()
    edge = graph.get_edge("a", "b")
    edge.judge_reasoning = "two cohort studies agree"
    edge.add_evidence(
        Evidence(content="x", source=Citation(url="https://study.org/1", title="t", snippet="x"), supports_hypothesis=True)
    )
    graph.add_node(CausalNode(id="d", label="Label D"))
    graph.add_edge(CausalEdge(source_id="c", target_id="d", hypothesis="shapes"))  # PROPOSED
    llm = RecordingLLM()
    state = create_initial_state("q")
    state["causal_graph"] = graph

    asyncio.run(WriterNode(llm)(state))

    prompt = llm.prompts[0]
    assert "Judge: two cohort studies agree" in prompt
    assert "Source for: https://study.org/1" in prompt
    assert "Label C shapes Label D" in prompt.split("=== NOT INVESTIGATED")[1]
    assert "Cite only the source URLs listed above" in prompt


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


def test_findings_are_counted_once_per_edge():
    class OutlineLLM(RecordingLLM):
        async def generate_structured(self, prompt, schema, system_prompt=None, temperature=0.0):
            section = SectionContent(title="Money", content="Burn matters.", key_points=["Label A raises Label B"])
            return ReportOutline(summary="s", sections=[section])

    state = create_initial_state("q")
    state["causal_graph"] = _graph()

    report = asyncio.run(WriterNode(OutlineLLM())(state))["final_report"]

    assert report.total_findings == 2
    assert "Burn matters.\n\n- Label A raises Label B" in report.to_markdown()


def test_long_source_titles_are_cut():
    from domain.models import Citation, Evidence

    ev = Evidence(content="x", source=Citation(url="https://a.org", title="T" * 300, snippet="x"), supports_hypothesis=True)

    line = WriterNode._source_line(ev)

    assert line.startswith("- [" + "T" * 99 + "…](https://a.org)")


def test_source_links_survive_newlines_and_parentheses():
    from domain.models import Citation, Evidence

    ev = Evidence(
        content="x",
        source=Citation(url="https://a.org/wiki/X_(y) z", title="Line one\nline two", snippet="x"),
        supports_hypothesis=True,
    )

    line = WriterNode._source_line(ev)

    assert line.startswith("- [Line one line two](https://a.org/wiki/X_%28y%29%20z)")
