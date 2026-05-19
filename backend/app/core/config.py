from __future__ import annotations

from functools import lru_cache
from typing import List

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM Judges
    gemini_api_key: str = ""
    openai_api_key: str = ""
    judge_models: str = "gemini-2.5-flash,gpt-4.1"

    # Qanun RAG System (your existing pipeline)
    qanun_api_base_url: str = "http://localhost:7000"
    qanun_api_key: str = ""

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_collection: str = "qanun_legal_clauses"

    # Qwen Embeddings
    qwen_embed_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    qwen_embed_api_key: str = ""
    qwen_embed_model: str = "text-embedding-v3"

    # Evaluator
    faithfulness_threshold: float = 0.6
    top_k_clauses: int = 5
    max_concurrent_evals: int = 5
    log_level: str = "INFO"

    @property
    def active_judge_models(self) -> List[str]:
        return [m.strip() for m in self.judge_models.split(",") if m.strip()]


@lru_cache()
def get_settings() -> Settings:
    return Settings()
