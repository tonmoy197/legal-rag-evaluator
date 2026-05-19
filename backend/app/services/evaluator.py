"""
Evaluation orchestrator.

For each Q&A pair:
  1. (optionally) Query Qanun RAG API for live answer + clauses
  2. Run all configured judge LLMs in parallel
  3. Aggregate scores (ensemble mean + majority vote)
  4. Detect failure modes and cross-lingual flags
  5. Compare against gold labels if available
"""
from __future__ import annotations

import asyncio
from collections import Counter
from typing import List, Optional, Tuple

from app.core.config import get_settings
from app.models.schemas import (
    BatchEvalRequest,
    BatchEvalResult,
    EvaluationResult,
    FailureMode,
    JudgeModel,
    JudgeScore,
    LegalQAPair,
    RetrievedClause,
)
from app.services.judge import run_judge
from app.services.qanun_client import query_qanun_rag
from app.services.retrieval import retrieve_clauses
from app.utils.metrics import compute_metrics


async def _evaluate_single(
    qa: LegalQAPair,
    judge_models: List[JudgeModel],
    use_qanun_api: bool,
) -> EvaluationResult:
    settings = get_settings()
    answer = qa.answer
    clauses: List[RetrievedClause] = []

    # ── Step 1: Get answer + clauses ──────────────────────────────────────
    if use_qanun_api:
        try:
            _, clauses = await query_qanun_rag(qa.question)
            # If answer wasn't pre-supplied, use the live RAG answer
            if not answer:
                rag_resp, clauses = await query_qanun_rag(qa.question)
                answer = rag_resp.answer
        except Exception:
            # Fallback: use Qdrant retrieval directly
            clauses = await retrieve_clauses(qa.question, top_k=settings.top_k_clauses)
    else:
        clauses = await retrieve_clauses(qa.question, top_k=settings.top_k_clauses)

    # ── Step 2: Run judges concurrently ──────────────────────────────────
    judge_tasks = [
        run_judge(judge, qa.question, answer or "", clauses)
        for judge in judge_models
    ]
    judge_scores: List[JudgeScore] = await asyncio.gather(*judge_tasks, return_exceptions=False)

    # ── Step 3: Aggregate ─────────────────────────────────────────────────
    scores = [j.faithfulness_score for j in judge_scores]
    labels = [j.entailment_label for j in judge_scores]
    ensemble_score = sum(scores) / len(scores) if scores else 0.0
    ensemble_label = 1 if sum(labels) > len(labels) / 2 else 0

    # Judge agreement: 1.0 means perfect agreement, 0.0 means max disagreement
    if len(scores) >= 2:
        agreement = 1.0 - abs(scores[0] - scores[1])
    else:
        agreement = 1.0

    # Cross-lingual flag: True if ANY judge flagged it
    cross_lingual = any(j.cross_lingual_flag for j in judge_scores)

    # Primary failure mode: most common across judges
    modes = [j.failure_mode for j in judge_scores if j.failure_mode != FailureMode.NONE]
    if modes:
        primary_failure = Counter(modes).most_common(1)[0][0]
    else:
        primary_failure = FailureMode.NONE

    # ── Step 4: Compare vs gold label ────────────────────────────────────
    correct: Optional[bool] = None
    if qa.gold_label is not None:
        correct = (ensemble_label == qa.gold_label)

    return EvaluationResult(
        qa_id=qa.id,
        question=qa.question,
        answer=answer or "",
        retrieved_clauses=clauses,
        judge_scores=judge_scores,
        ensemble_score=round(ensemble_score, 4),
        ensemble_label=ensemble_label,
        judge_agreement=round(agreement, 4),
        cross_lingual_flag=cross_lingual,
        primary_failure_mode=primary_failure,
        gold_label=qa.gold_label,
        correct_prediction=correct,
    )


async def run_batch_evaluation(request: BatchEvalRequest) -> BatchEvalResult:
    """Evaluate all samples with a concurrency cap."""
    settings = get_settings()
    semaphore = asyncio.Semaphore(settings.max_concurrent_evals)

    async def _guarded(qa: LegalQAPair) -> EvaluationResult:
        async with semaphore:
            return await _evaluate_single(qa, request.judge_models, request.use_qanun_api)

    tasks = [_guarded(qa) for qa in request.samples]
    results: List[EvaluationResult] = await asyncio.gather(*tasks)

    # ── Aggregate metrics ─────────────────────────────────────────────────
    annotated = [r for r in results if r.gold_label is not None]
    y_true = [r.gold_label for r in annotated]
    y_pred = [r.ensemble_label for r in annotated]
    precision, recall, f1 = compute_metrics(y_true, y_pred)  # type: ignore[arg-type]

    avg_faith = sum(r.ensemble_score for r in results) / len(results) if results else 0.0
    cross_lingual_rate = sum(1 for r in results if r.cross_lingual_flag) / len(results) if results else 0.0
    judge_agreement_avg = sum(r.judge_agreement for r in results) / len(results) if results else 0.0

    failure_counts: Counter = Counter()
    for r in results:
        failure_counts[r.primary_failure_mode.value] += 1

    return BatchEvalResult(
        total=len(request.samples),
        evaluated=len(results),
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        avg_faithfulness=round(avg_faith, 4),
        cross_lingual_rate=round(cross_lingual_rate, 4),
        failure_mode_distribution=dict(failure_counts),
        judge_agreement_avg=round(judge_agreement_avg, 4),
        results=results,
    )
