"""
Client for the existing Qanun legal drafting / RAG pipeline.

Calls your main system's API to:
  1. Get a generated answer for a query
  2. Get the retrieved statutory clauses used

Adjust the endpoint paths to match your actual API.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from app.core.config import get_settings
from app.models.schemas import QanunRAGResponse, RetrievedClause


def _build_headers() -> Dict[str, str]:
    settings = get_settings()
    headers = {"Content-Type": "application/json"}
    if settings.qanun_api_key:
        headers["X-API-Key"] = settings.qanun_api_key
    return headers


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8))
async def query_qanun_rag(
    question: str,
    top_k: Optional[int] = None,
) -> QanunRAGResponse:
    """
    POST /api/query  →  { answer, retrieved_clauses, query }

    Adjust the endpoint to match your Qanun API contract.
    """
    settings = get_settings()
    k = top_k or settings.top_k_clauses

    payload = {
        "query": question,
        "top_k": k,
        "language": "auto",   # your pipeline handles Bangla/English detection
    }

    t0 = time.monotonic()
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(
            f"{settings.qanun_api_base_url}/api/query",
            json=payload,
            headers=_build_headers(),
        )
        resp.raise_for_status()

    latency = int((time.monotonic() - t0) * 1000)
    data: Dict[str, Any] = resp.json()

    # ── Normalise retrieved clauses ──────────────────────────────────────────
    clauses: List[RetrievedClause] = []
    for raw in data.get("retrieved_clauses", []):
        clauses.append(
            RetrievedClause(
                clause_id=raw.get("id", raw.get("clause_id", "unknown")),
                text=raw.get("text", raw.get("content", "")),
                act_name=raw.get("act_name", raw.get("source", "")),
                section=raw.get("section", raw.get("section_no", "")),
                language=raw.get("language", "bn"),
                score=float(raw.get("score", raw.get("similarity", 0.0))),
                is_amended=raw.get("is_amended", False),
                amendment_date=raw.get("amendment_date"),
            )
        )

    return QanunRAGResponse(
        answer=data.get("answer", ""),
        retrieved_clauses=[c.model_dump() for c in clauses],
        query=question,
        latency_ms=latency,
    ), clauses
