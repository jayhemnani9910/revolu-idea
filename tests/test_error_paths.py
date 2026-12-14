"""What happens when the LLM is down."""
import asyncio

from config.settings import Settings
from container import Container
from main import run_research


class DownLLM:
    async def generate_structured(self, *args, **kwargs):
        raise RuntimeError("provider unavailable")


def test_planner_failure_gives_no_report(tmp_path):
    container = Container(Settings(llm_provider="mock", search_provider="mock", output_dir=str(tmp_path)))
    container._llm = DownLLM()

    final_state = asyncio.run(run_research("q", container))

    assert not (final_state or {}).get("final_report")
