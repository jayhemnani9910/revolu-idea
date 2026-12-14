#!/usr/bin/env python3
"""CAG Deep Research System - CLI entrypoint"""
import asyncio
import argparse
import sys
import warnings
from datetime import datetime

from container import Container
from domain.exceptions import ConfigError
from agents.state import create_initial_state

# Filter annoyance warnings
warnings.filterwarnings("ignore", category=RuntimeWarning, module="ddgs")
warnings.filterwarnings("ignore", category=RuntimeWarning, module="adapters.duckduckgo_adapter")


async def run_research(query: str, container: Container) -> dict:
    print("\n" + "=" * 60)
    print("CAG DEEP RESEARCH SYSTEM")
    print("=" * 60)
    print(f"Query: {query}")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60 + "\n")

    initial_state = create_initial_state(query=query, max_depth=container.settings.max_recursion_depth)
    graph = container.get_graph()

    final_state = None
    # Each investigation cycle is 4 steps (auditor, selector, investigate, judge),
    # plus planner and writer. Scale the limit so a high MAX_RECURSION_DEPTH still finishes.
    recursion_limit = max(100, 4 * container.settings.max_recursion_depth + 10)
    async for event in graph.astream(initial_state, config={"recursion_limit": recursion_limit}):
        for node_name, updates in event.items():
            print(f"[{node_name}] completed")
            for msg in updates.get("audit_feedback", [])[-2:]:
                print(f"  -> {msg[:100]}")
            if updates.get("error"):
                print(f"  ERROR: {updates['error']}")
            final_state = updates

    return final_state


async def main() -> int:
    parser = argparse.ArgumentParser(description="CAG Deep Research System")
    parser.add_argument("query", nargs="?", help="Research query")
    parser.add_argument("--model", default=None, help="LLM model to use (API provider)")
    args = parser.parse_args()

    if not args.query:
        args.query = input("Enter research query: ").strip()
        if not args.query:
            print("No query. Exiting.")
            return 1

    container = Container()
    if args.model:
        container.settings.llm_model = args.model

    try:
        result = await run_research(args.query, container)
    except ConfigError as e:
        print(f"\nConfig error: {e}\nSee .env.example.")
        return 2

    report = result.get("final_report") if result else None
    if report:
        print("\n" + "=" * 60)
        print("RESEARCH COMPLETE")
        print("=" * 60)
        print(f"\nTopic: {report.topic}")
        print(f"Status: {report.verification_status}")
        print(f"Findings: {report.total_findings}")
        print("\n" + "-" * 60)
        print(report.to_markdown())

        path = await container.storage.save_report(report)
        print(f"\nSaved to: {path}")
        return 0

    print("\nNo report generated.")
    return 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
