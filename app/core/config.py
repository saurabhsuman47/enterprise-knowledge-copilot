from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Enterprise Knowledge Copilot"
    database_url: str

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimension: int = 384
    embedding_device: str = "cpu"

    # Content tokens, excluding the embedding model's special tokens.
    chunk_size: int = 250
    chunk_overlap: int = 30

    llm_model: str | None = None
    llm_endpoint: str | None = None
    llm_api_key: SecretStr | None = None
    llm_context_limit: int | None = Field(default=None, ge=1)
    llm_token_encoding: str | None = None
    llm_output_limit: int = Field(default=512, ge=1)
    llm_timeout_seconds: float = Field(default=30.0, gt=0)
    llm_max_retries: int = Field(default=2, ge=0, le=5)

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
