"""
Qwen embeddings (text-embedding-v3) + Qdrant retrieval.

Used when we want to re-retrieve clauses independently of the Qanun pipeline
(e.g. for ablation studies or when clauses aren't returned by the API).
"""
from __future__ import annotations

from typing import List

from openai import AsyncOpenAI
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import ScoredPoint

from app.core.config import get_settings
from app.models.schemas import RetrievedClause


def _get_embed_client() -> AsyncOpenAI:
    settings = get_settings()
    return AsyncOpenAI(
        api_key=settings.qwen_embed_api_key,
        base_url=settings.qwen_embed_base_url,
    )


def _get_qdrant_client() -> AsyncQdrantClient:
    settings = get_settings()
    return AsyncQdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key or None,
    )


async def embed_text(text: str) -> List[float]:
    """Embed a single text using Qwen text-embedding-v3."""
    settings = get_settings()
    client = _get_embed_client()
    resp = await client.embeddings.create(
        model=settings.qwen_embed_model,
        input=text,
    )
    return resp.data[0].embedding


async def retrieve_clauses(
    query: str,
    top_k: int | None = None,
) -> List[RetrievedClause]:
    """Embed query → search Qdrant → return top-k statutory clauses."""
    settings = get_settings()
    k = top_k or settings.top_k_clauses

    vector = await embed_text(query)

    qdrant = _get_qdrant_client()
    hits: List[ScoredPoint] = await qdrant.search(
        collection_name=settings.qdrant_collection,
        query_vector=vector,
        limit=k,
        with_payload=True,
    )

    clauses: List[RetrievedClause] = []
    for hit in hits:
        p = hit.payload or {}
        clauses.append(
            RetrievedClause(
                clause_id=str(hit.id),
                text=p.get("text", ""),
                act_name=p.get("act_name", ""),
                section=p.get("section", ""),
                language=p.get("language", "bn"),
                score=float(hit.score),
                is_amended=p.get("is_amended", False),
                amendment_date=p.get("amendment_date"),
            )
        )
    return clauses
