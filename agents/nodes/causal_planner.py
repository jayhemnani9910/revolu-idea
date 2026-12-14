"""Causal Planner Node - Generates the Causal DAG from user query."""
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, Field, field_validator

from ports.llm import LLMPort
from agents.state import ResearchState
from domain.causal_models import CausalGraph, CausalNode, CausalEdge


SYSTEM_PROMPT = """You are a Principal Investigator and Causal Inference Expert.
Your task is to analyze research queries and construct Causal Directed Acyclic Graphs (DAGs).

Key principles:
1. Identify VARIABLES (causes, effects, mediators, confounders)
2. Establish CAUSAL MECHANISMS (not just correlations)
3. Consider ALTERNATIVE EXPLANATIONS
4. Think about CONFOUNDERS that might create spurious relationships

Output a structured causal graph with:
- Nodes: The key variables/concepts
- Edges: The proposed causal relationships with clear hypotheses

Remember: Correlation does not imply causation. Be rigorous."""


NODE_TYPES = ("VARIABLE", "OUTCOME", "CONFOUNDER", "MEDIATOR")


class PlannerNode(BaseModel):
    """One variable in the planned DAG."""

    id: str = Field(..., description="Short unique id, e.g. 'burn_rate'")
    label: str = Field(default="", description="Human-readable name")
    description: str = Field(default="")
    node_type: Literal["VARIABLE", "OUTCOME", "CONFOUNDER", "MEDIATOR"] = Field(default="VARIABLE")

    @field_validator("node_type", mode="before")
    @classmethod
    def _normalize_node_type(cls, value: Any) -> str:
        # Models often answer "outcome" or invent types like "CAUSE"; keep the run going.
        text = str(value or "").strip().upper()
        return text if text in NODE_TYPES else "VARIABLE"


class PlannerEdge(BaseModel):
    """One proposed cause -> effect link."""

    source_id: str = Field(..., validation_alias=AliasChoices("source_id", "source", "from"))
    target_id: str = Field(..., validation_alias=AliasChoices("target_id", "target", "to"))
    hypothesis: str = Field(default="influences", description="e.g. 'increases', 'leads to'")


class PlannerOutput(BaseModel):
    """Structured output from the planner."""

    research_goal: str = Field(
        ..., description="Refined, specific research objective"
    )
    nodes: list[PlannerNode] = Field(..., description="The causal variables")
    edges: list[PlannerEdge] = Field(..., description="The proposed causal edges between node ids")
    reasoning: str = Field(
        ..., description="Explanation of the causal structure"
    )


class CausalPlannerNode:
    """
    The Causal Planner (Hypothesis Generator).
    Converts user query into a structured Causal DAG.

    This is the "System 2" thinking component that provides
    the research structure before any evidence gathering.
    """

    def __init__(self, llm: LLMPort):
        """
        Initialize the planner node.

        Args:
            llm: LLM port for generation
        """
        self.llm = llm

    async def __call__(self, state: ResearchState) -> dict[str, Any]:
        """
        Execute the planning step.

        Args:
            state: Current research state

        Returns:
            State updates with causal_graph and research_goal
        """
        print(f"--- Causal Planner: Analyzing '{state['root_query'][:50]}...' ---")

        # Initial planning: create new graph
        return await self._create_initial_graph(state)

    async def _create_initial_graph(self, state: ResearchState) -> dict[str, Any]:
        """Create the initial causal graph from the query."""
        prompt = f"""
Analyze this research query and construct a Causal DAG:

QUERY: {state['root_query']}

Instructions:
1. Identify 3-7 key VARIABLES (concepts/factors) relevant to this query
2. Determine which variables are:
   - OUTCOME: The main effect/result we want to understand
   - VARIABLE: Regular causal factors
   - CONFOUNDER: Variables that might cause spurious correlations
   - MEDIATOR: Variables that transmit causal effects

3. Define CAUSAL EDGES between variables:
   - Each edge should have a clear causal hypothesis
   - Consider both direct and indirect effects
   - Think about what mechanisms connect the variables

4. Refine the research goal into a specific, testable statement

Example format:
- Nodes: [Factor A (VARIABLE), Factor B (MEDIATOR), Outcome C (OUTCOME)]
- Edges: [A -> B: "increases", B -> C: "leads to"]
"""

        try:
            result = await self.llm.generate_structured(
                prompt=prompt,
                schema=PlannerOutput,
                system_prompt=SYSTEM_PROMPT,
            )

            # Build the CausalGraph from planner output
            graph = CausalGraph(root_query=state["root_query"])

            # Add nodes
            for planned_node in result.nodes:
                node_id = planned_node.id.strip() or f"node_{len(graph.nodes)}"
                node = CausalNode(
                    id=node_id,
                    label=planned_node.label or node_id,
                    description=planned_node.description,
                    node_type=planned_node.node_type,
                )
                graph.add_node(node)

            # Add edges
            skipped_edges: list[str] = []
            cycle_edges: list[str] = []
            for planned_edge in result.edges:
                source_id = planned_edge.source_id.strip()
                target_id = planned_edge.target_id.strip()
                if not source_id or not target_id:
                    skipped_edges.append(f"{source_id or '?'} -> {target_id or '?'} (missing ids)")
                    continue
                if not graph.get_node(source_id) or not graph.get_node(target_id):
                    skipped_edges.append(f"{source_id} -> {target_id} (unknown node id)")
                    continue

                edge = CausalEdge(
                    source_id=source_id,
                    target_id=target_id,
                    hypothesis=planned_edge.hypothesis,
                    status="PROPOSED",
                )
                if graph.add_edge(edge):
                    # Maintain DAG invariant by rejecting edges that introduce cycles.
                    if not graph.is_dag():
                        graph.edges.pop()
                        cycle_edges.append(edge.edge_label)

            if cycle_edges:
                print("Warning: Planner proposed cyclic edges; removed to preserve DAG.")
            if skipped_edges:
                print("Warning: Planner proposed invalid edges; skipped.")

            print(f"Created graph with {len(graph.nodes)} nodes and {len(graph.edges)} edges")

            extra_feedback: list[str] = []
            if skipped_edges:
                extra_feedback.append(f"Planner: Skipped {len(skipped_edges)} invalid edge(s)")
            if cycle_edges:
                extra_feedback.append(f"Planner: Removed {len(cycle_edges)} cyclic edge(s)")

            return {
                "causal_graph": graph,
                "research_goal": result.research_goal,
                "audit_feedback": [f"Planner: Created DAG - {result.reasoning[:200]}"] + extra_feedback,
            }

        except Exception as e:
            print(f"Planner error: {e}")
            # Return minimal graph on error
            return {
                "causal_graph": CausalGraph(root_query=state["root_query"]),
                "research_goal": state["root_query"],
                "error": f"Planner failed: {str(e)}",
            }
