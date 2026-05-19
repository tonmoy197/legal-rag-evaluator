from fastapi import APIRouter
from app.core.config import get_settings

router = APIRouter(prefix="/api", tags=["system"])


@router.get("/health")
async def health():
    return {"status": "ok"}


@router.get("/config")
async def config():
    settings = get_settings()
    return {
        "judge_models": settings.active_judge_models,
        "faithfulness_threshold": settings.faithfulness_threshold,
        "top_k_clauses": settings.top_k_clauses,
        "qdrant_collection": settings.qdrant_collection,
        "qanun_api_base_url": settings.qanun_api_base_url,
    }
