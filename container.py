"""Dependency Injection Container - Wires up the application."""
from pathlib import Path

from config.settings import Settings
from domain.exceptions import ConfigError
from ports.llm import LLMPort
from ports.search import SearchPort
from ports.storage import StoragePort
from graph.cag_graph import ParallelCAGGraphBuilder


# Production chat models on Groq's free/developer tiers. The Llama, Qwen, Kimi and
# compound models were shut down or made enterprise-only in 2026; Groq names the
# gpt-oss models as their replacements (console.groq.com/docs/deprecations).
DEFAULT_GROQ_CHAT_MODEL_POOL: list[str] = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
]

# GitHub Models pool (via Azure inference endpoint)
# Rate limits: Low tier = 15 RPM / 150 RPD, High tier = 10 RPM / 50 RPD
DEFAULT_GITHUB_MODEL_POOL: list[str] = [
    # Low tier (15 RPM, 150 RPD) - best for high-volume research
    "gpt-4o-mini",
    "gpt-4.1-mini",
    # High tier (10 RPM, 50 RPD) - use sparingly
    "gpt-4o",
    "gpt-4.1",
]


class Container:
    """Dependency Injection Container."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings()
        self._llm: LLMPort | None = None
        self._searcher: SearchPort | None = None
        self._storage: StoragePort | None = None

    def _round_robin_start_index(self, pool_size: int) -> int:
        if pool_size <= 1:
            return 0

        try:
            output_dir = Path(self.settings.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            idx_file = output_dir / ".llm_model_index"

            current = 0
            if idx_file.exists():
                try:
                    current = int((idx_file.read_text(encoding="utf-8") or "0").strip())
                except Exception:
                    current = 0

            start = current % pool_size
            idx_file.write_text(str((start + 1) % pool_size), encoding="utf-8")
            return start
        except Exception:
            return 0

    @property
    def llm(self) -> LLMPort:
        if self._llm is None:
            if (self.settings.llm_provider or "").strip().lower() == "mock":
                from adapters.mock_adapters import MockLLMAdapter
                print("Using Mock LLM")
                self._llm = MockLLMAdapter()
                return self._llm

            from adapters.openai_compatible_adapter import OpenAICompatibleAdapter
            from adapters.fallback_llm_adapter import FallbackLLMAdapter

            if not self.settings.llm_api_key:
                raise ConfigError(
                    "Missing LLM_API_KEY in .env. "
                    "Set LLM_API_KEY (and optionally LLM_BASE_URL / LLM_MODEL)."
                )

            raw_models = (self.settings.llm_model or "").strip()
            provider_lower = self.settings.llm_provider.strip().lower()
            if not self.settings.llm_base_url.strip():
                raise ConfigError("LLM_BASE_URL is empty. Set it, or remove the line to use Groq's URL.")
            # The default base URL is Groq's. Never send another provider's key there.
            if provider_lower != "groq" and "llm_base_url" not in self.settings.model_fields_set:
                raise ConfigError(
                    f"LLM_PROVIDER={self.settings.llm_provider} needs LLM_BASE_URL. "
                    "The default URL is Groq's, so the key was not sent anywhere."
                )
            if raw_models.lower() in {"auto", "all"}:
                if provider_lower == "groq":
                    models = list(DEFAULT_GROQ_CHAT_MODEL_POOL)
                elif provider_lower == "github":
                    models = list(DEFAULT_GITHUB_MODEL_POOL)
                else:
                    raise ConfigError("LLM_MODEL=auto only works with groq/github; set LLM_MODEL")
            else:
                models = [m.strip() for m in raw_models.split(",") if m.strip()]

            # Safety: don't accidentally route research calls to guard/safeguard models.
            models = [
                m
                for m in models
                if "guard" not in m.lower() and "safeguard" not in m.lower()
            ]
            models = list(dict.fromkeys(models))  # de-dupe, preserve order
            if not models:
                raise ConfigError("LLM_MODEL is empty. Set LLM_MODEL in .env.")

            start_index = self._round_robin_start_index(len(models))
            if len(models) == 1:
                print(f"Using API LLM ({self.settings.llm_provider}) with model: {models[0]}")
            else:
                print(
                    f"Using API LLM ({self.settings.llm_provider}) with model pool ({len(models)}). "
                    f"Start model: {models[start_index]}"
                )

            adapters = [
                OpenAICompatibleAdapter(
                    api_key=self.settings.llm_api_key,
                    model_name=model,
                    base_url=self.settings.llm_base_url,
                    temperature=self.settings.temperature,
                    max_tokens=self.settings.max_tokens,
                    provider_name=self.settings.llm_provider,
                )
                for model in models
            ]

            self._llm = (
                adapters[0]
                if len(adapters) == 1
                else FallbackLLMAdapter(adapters, start_index=start_index)
            )
        return self._llm

    @property
    def searcher(self) -> SearchPort:
        if self._searcher is None:
            provider = (self.settings.search_provider or "").strip().lower()

            if provider == "exa" and self.settings.exa_api_key:
                from adapters.exa_adapter import ExaSearchAdapter
                print("Using Exa search")
                self._searcher = ExaSearchAdapter(api_key=self.settings.exa_api_key)
            elif provider == "tavily" and self.settings.tavily_api_key:
                from adapters.tavily_adapter import TavilySearchAdapter
                print("Using Tavily search")
                self._searcher = TavilySearchAdapter(api_key=self.settings.tavily_api_key)
            elif provider == "mock":
                from adapters.mock_adapters import MockSearchAdapter
                print("Using mock search")
                self._searcher = MockSearchAdapter()
            elif provider == "duckduckgo":
                from adapters.duckduckgo_adapter import DuckDuckGoSearchAdapter
                print("Using DuckDuckGo search (Free)")
                self._searcher = DuckDuckGoSearchAdapter()
            else:
                # Auto-select based on available keys
                if self.settings.exa_api_key:
                    from adapters.exa_adapter import ExaSearchAdapter
                    print("Exa key found, using Exa search")
                    self._searcher = ExaSearchAdapter(api_key=self.settings.exa_api_key)
                elif self.settings.tavily_api_key:
                    from adapters.tavily_adapter import TavilySearchAdapter
                    print("Tavily key found, using Tavily search")
                    self._searcher = TavilySearchAdapter(api_key=self.settings.tavily_api_key)
                else:
                    raise ConfigError(
                        "No search key found. Set TAVILY_API_KEY/EXA_API_KEY, "
                        "or SEARCH_PROVIDER=duckduckgo or mock"
                    )
        return self._searcher

    @property
    def storage(self) -> StoragePort:
        if self._storage is None:
            from adapters.local_storage import LocalStorageAdapter
            self._storage = LocalStorageAdapter(base_path=self.settings.output_dir)
        return self._storage

    def get_graph(self):
        builder = ParallelCAGGraphBuilder(
            llm=self.llm,
            searcher=self.searcher,
            max_depth=self.settings.max_recursion_depth,
            max_investigations_per_edge=self.settings.max_investigations_per_edge,
        )
        return builder.build()
