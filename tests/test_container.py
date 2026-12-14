"""Model pool wiring (no network)."""
from config.settings import Settings
from container import Container

RETIRED_ON_GROQ = {
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "qwen/qwen3-32b",
    "moonshotai/kimi-k2-instruct",
    "moonshotai/kimi-k2-instruct-0905",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "meta-llama/llama-4-maverick-17b-128e-instruct",
    "groq/compound",
    "groq/compound-mini",
}


def test_groq_auto_pool_uses_only_live_models(tmp_path):
    settings = Settings(_env_file=None, llm_provider="groq", llm_api_key="k", llm_model="auto", output_dir=str(tmp_path))

    llm = Container(settings).llm

    models = [a.model_name for a in llm._adapters]
    assert models[0] in ("openai/gpt-oss-120b", "openai/gpt-oss-20b")
    assert set(models) == {"openai/gpt-oss-120b", "openai/gpt-oss-20b"}
    assert not RETIRED_ON_GROQ & set(models)


def test_non_groq_key_is_not_sent_to_the_default_groq_url(tmp_path, monkeypatch):
    import pytest

    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    settings = Settings(_env_file=None, llm_provider="deepseek", llm_api_key="k", llm_model="deepseek-chat", output_dir=str(tmp_path))

    with pytest.raises(ValueError, match="LLM_BASE_URL"):
        Container(settings).llm


def test_non_groq_provider_with_its_own_url_is_fine(tmp_path):
    settings = Settings(
        _env_file=None,
        llm_provider="deepseek",
        llm_api_key="k",
        llm_model="deepseek-chat",
        llm_base_url="https://api.deepseek.com",
        output_dir=str(tmp_path),
    )

    assert Container(settings).llm.model_name == "deepseek-chat"


def test_blank_base_url_is_refused(tmp_path):
    import pytest

    settings = Settings(
        _env_file=None, llm_provider="deepseek", llm_api_key="k", llm_model="m", llm_base_url="  ", output_dir=str(tmp_path)
    )

    with pytest.raises(ValueError, match="LLM_BASE_URL is empty"):
        Container(settings).llm


def test_adapter_has_no_default_host_for_an_empty_url():
    import pytest

    from adapters.openai_compatible_adapter import OpenAICompatibleAdapter

    with pytest.raises(ValueError):
        OpenAICompatibleAdapter(api_key="k", model_name="m", base_url="")


def test_auto_pool_is_groq_only(tmp_path):
    import pytest

    settings = Settings(
        _env_file=None,
        llm_provider="github",
        llm_api_key="k",
        llm_model="auto",
        llm_base_url="https://models.github.ai/inference",
        output_dir=str(tmp_path),
    )

    with pytest.raises(ValueError, match="only works with groq"):
        Container(settings).llm
