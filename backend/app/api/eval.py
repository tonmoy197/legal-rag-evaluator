"""
Evaluation API endpoints.

POST /api/eval/single     — evaluate one Q&A pair live
POST /api/eval/batch      — evaluate a batch of Q&A pairs
GET  /api/eval/{eval_id}  — retrieve stored batch result
"""
from __future__ import annotations

import uuid
from typing import Dict

from fastapi import APIRouter, BackgroundTasks, HTTPException

from app.models.schemas import (
    BatchEvalRequest,
    BatchEvalResult,
    EvaluationResult,
    JudgeModel,
    LegalQAPair,
    SingleEvalRequest,
)
from app.services.evaluator import run_batch_evaluation, _evaluate_single

router = APIRouter(prefix="/api/eval", tags=["evaluation"])

# In-memory store for batch results (swap for Redis / DB in production)
_batch_store: Dict[str, BatchEvalResult] = {}


@router.post("/single", response_model=EvaluationResult)
async def evaluate_single(req: SingleEvalRequest):
    """
    Evaluate a single question–answer pair.

    If `answer` is omitted, the live Qanun RAG API is called.
    If `clauses` are omitted, Qdrant retrieval is used.
    """
    qa = LegalQAPair(
        question=req.question,
        answer=req.answer or "",
    )
    use_api = req.answer is None  # only call Qanun if no answer provided
    result = await _evaluate_single(qa, req.judge_models, use_qanun_api=use_api)
    return result


@router.post("/batch", response_model=Dict[str, str])
async def start_batch_eval(
    req: BatchEvalRequest,
    background_tasks: BackgroundTasks,
):
    """
    Start a batch evaluation job (runs in background).
    Returns immediately with an eval_id to poll.
    """
    eval_id = str(uuid.uuid4())

    async def _run():
        result = await run_batch_evaluation(req)
        result.eval_id = eval_id
        _batch_store[eval_id] = result

    background_tasks.add_task(_run)
    return {"eval_id": eval_id, "status": "running"}


@router.post("/batch/sync", response_model=BatchEvalResult)
async def run_batch_eval_sync(req: BatchEvalRequest):
    """
    Run batch evaluation synchronously (waits for completion).
    Use for smaller batches (< 20 samples) or scripts.
    """
    result = await run_batch_evaluation(req)
    _batch_store[result.eval_id] = result
    return result


@router.get("/batch/{eval_id}", response_model=BatchEvalResult)
async def get_batch_result(eval_id: str):
    """Poll for a batch evaluation result."""
    if eval_id not in _batch_store:
        raise HTTPException(status_code=404, detail="Evaluation not found or still running")
    return _batch_store[eval_id]


@router.get("/batch/{eval_id}/status")
async def get_batch_status(eval_id: str):
    if eval_id in _batch_store:
        r = _batch_store[eval_id]
        return {"eval_id": eval_id, "status": "done", "evaluated": r.evaluated, "total": r.total}
    return {"eval_id": eval_id, "status": "running"}
