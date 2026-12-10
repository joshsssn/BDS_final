"""Application settings, read from environment variables and `.env`.

Owner: B. Every variable is listed in `.env.example`; add new ones there too.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration. Each field maps to the upper-case variable of the same name."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "change-me-please"
    neo4j_database: str = "neo4j"
    neo4j_query_timeout_s: float = 10.0

    api_key: str = ""

    llm_provider: str = "fake"
    llm_model_small: str = "claude-haiku-5-5"
    llm_model_large: str = "claude-sonnet-5-5"
    llm_base_url: str = ""
    anthropic_api_key: str = ""
    openai_api_key: str = ""
    # Comma-separated models tried in order when the main one keeps failing (e.g. an OpenRouter `:free` model).
    llm_fallback_models: str = ""
    # Extra attempts (with exponential backoff) after the SDK's own retries, for errors an OpenAI-compatible
    # gateway returns inside an HTTP 200 body (OpenRouter: provider error, empty `choices`).
    llm_extra_attempts: int = 2

    # Document RAG (BDS project): cosine below which a passage is not relevant enough to be cited (the index
    # directory is read by `rag.retrieve` from `RAG_INDEX_DIR`, so that the package also works without the app).
    rag_min_score: float = 0.62

    duckdb_path: str = "data/transfermarkt-datasets.duckdb"
    scope_competitions: str = "GB1,ES1,IT1,L1,FR1,PO1,NL1"
    scope_from_season: int = 2015

    @property
    def fallback_models(self) -> list[str]:
        """Fallback models parsed from `LLM_FALLBACK_MODELS`."""
        return [model.strip() for model in self.llm_fallback_models.split(",") if model.strip()]

    @property
    def competitions(self) -> list[str]:
        """Competition codes kept by the ingestion, parsed from `SCOPE_COMPETITIONS`."""
        return [code.strip() for code in self.scope_competitions.split(",") if code.strip()]


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings (cached)."""
    return Settings()
