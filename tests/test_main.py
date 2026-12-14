"""CLI exit codes."""
import asyncio

import main


def test_exit_code_is_nonzero_when_no_report(monkeypatch, tmp_path):
    async def no_report(query, container):
        return {"audit_feedback": ["FATAL ERROR: planner failed"]}

    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("SEARCH_PROVIDER", "mock")
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(main, "run_research", no_report)
    monkeypatch.setattr("sys.argv", ["main.py", "q"])

    assert asyncio.run(main.main()) == 1


def test_exit_code_is_zero_when_report_saved(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("SEARCH_PROVIDER", "mock")
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr("sys.argv", ["main.py", "Why do startups fail?"])

    assert asyncio.run(main.main()) == 0
    assert list((tmp_path / "reports").glob("*.md"))
