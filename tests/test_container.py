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
    settings = Settings(llm_provider="groq", llm_api_key="k", llm_model="auto", output_dir=str(tmp_path))

    llm = Container(settings).llm

    models = [a.model_name for a in llm._adapters]
    assert models[0] in ("openai/gpt-oss-120b", "openai/gpt-oss-20b")
    assert set(models) == {"openai/gpt-oss-120b", "openai/gpt-oss-20b"}
    assert not RETIRED_ON_GROQ & set(models)
