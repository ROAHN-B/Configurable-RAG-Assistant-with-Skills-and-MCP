from functools import lru_cache
from pathlib import Path
from typing import Literal
import sys

from pydantic import SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore")

    # Storage
    database_url: str = "postgresql://rag:rag@localhost:5432/rag" 

    # Embeddings (bge-m3 produces 1024-dim vectors; the DB column size must match)
    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = 1024

    # LLM provider, swappable through config
    llm_provider: Literal["gemini", "ollama"] = "gemini"
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-2.5-flash"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"

    default_collection: str | None=None

    cors_origins: str = "http://localhost:3000"
    log_level: str= "INFO"

    trace_file: str | None = None
    trace_content: bool = True

    rewrite_queries: bool = True 
    rewrite_history_turns: int = 3
    price_input_per_m: float = 0.0
    price_output_per_m: float = 0.0

    context_budget_tokens: int = 350
    context_expand_top: int = 3


    # Retrieval
    top_k: int = 5
    candidate_k: int = 30
    # None disables the retrieval gate until a threshold has been tuned on the eval set.
    refusal_threshold: float | None = None

    # Which search the assistant uses: dense, sparse (keyword) or hybrid (both, fused with RRF).
    retrieval_mode: Literal["dense", "sparse", "hybrid","rerank"] = "hybrid"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    
    # Chunking (semantic; see design doc section 4)
    chunk_min_tokens: int = 150
    chunk_max_tokens: int = 700
    breakpoint_percentile: int = 90

    # Paths and auth
    skills_dir: Path = PROJECT_ROOT / "skills"
    skill_match_threshold: float = 0.35
    skill_match_margin: float = 0.05
    mcp_http_token: SecretStr | None = None
    api_token: SecretStr | None = None
    max_upload_mb: int = 50
    mcp_host: str = "127.0.0.1"
    mcp_port: int = 8765
    process_control: bool = False
    inspector_client_port: int = 6274
    inspector_host: str = "127.0.0.1"
    inspector_server_port: int = 6277

    @field_validator("refusal_threshold", mode="before")
    @classmethod
    def _blank_threshold_is_unset(cls, value):
        return None if isinstance(value, str) and not value.strip() else value

    @model_validator(mode="after")
    def _check_consistency(self) -> "Settings":
        if self.top_k > self.candidate_k:
            raise ValueError("TOP_K must not exceed CANDIDATE_K")
        if self.chunk_min_tokens >= self.chunk_max_tokens:
            raise ValueError("CHUNK_MIN_TOKENS must be smaller than CHUNK_MAX_TOKENS")
        if not 0 <= self.skill_match_threshold <= 1 or not 0 <= self.skill_match_margin <= 1:
            raise ValueError("SKILL_MATCH_THRESHOLD and SKILL_MATCH_MARGIN must be between 0 and 1")
        if not 50 <= self.breakpoint_percentile <= 99:
            raise ValueError("BREAKPOINT_PERCENTILE must be between 50 and 99")
        return self


@lru_cache
def get_settings() -> Settings:
    #Cached so the .env file is parsed once per process.
    print("Settings are configured", file=sys.stderr)
    return Settings()