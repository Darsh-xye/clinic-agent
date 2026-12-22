"""Settings read from environment variables or a .env file."""

from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://clinic:clinic@localhost:5432/clinic"
    clinic_id: int = 1

    # LLM. The key is only needed to talk to the agent for real; tests use a stub.
    groq_api_key: SecretStr | None = None
    groq_model: str = "openai/gpt-oss-120b"
    groq_reasoning_effort: str | None = "low"  # gpt-oss only: low, medium or high
    llm_timeout_s: float = 5.0

    # Router: "llm" (GPT-OSS only) or "lora" (fine-tuned classifier first, LLM for the
    # rest). See train/ and docs/router.md. The threshold is tuned on the dev set only.
    router: Literal["llm", "lora"] = "llm"
    intent_adapter: str = "models/intent-lora"
    intent_threshold: float = 0.995

    # RAG over data/docs (see rag.py). Each stage can be switched off for ablations.
    rag_enabled: bool = True  # false: the faq node uses the old all-facts-in-the-prompt path
    docs_dir: str = "data/docs"
    embed_model: str = "BAAI/bge-m3"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    # Defaults picked on the eval's dev split (docs/evaluation.md): vector search on the
    # caller's own words matched the full hybrid pipeline there and is about 20x faster
    # on CPU, so full-text search and the reranker are off unless switched on.
    rag_vector: bool = True
    rag_fts: bool = False
    rag_rerank: bool = False
    rag_candidates: int = 20  # from each search, before merging
    rag_top_k: int = 4  # chunks handed to the LLM
    rag_min_score: float | None = None  # reranker cut-off; only used with the reranker on
    rag_query: Literal["raw", "rewrite", "both"] = "raw"


@lru_cache
def get_settings() -> Settings:
    return Settings()
