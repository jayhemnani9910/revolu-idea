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


def test_missing_key_is_a_clean_config_error(monkeypatch, tmp_path, capsys):
    for var in ("LLM_API_KEY", "LLM_BASE_URL", "TAVILY_API_KEY", "EXA_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path))
    monkeypatch.chdir(tmp_path)  # no .env here
    monkeypatch.setattr("sys.argv", ["main.py", "q"])

    assert asyncio.run(main.main()) == 2
    assert "Config error: Missing LLM_API_KEY" in capsys.readouterr().out
