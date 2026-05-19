from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class JudgeModel(str, Enum):
    GEMINI = "gemini-2.5-flash"
    GPT4 = "gpt-4.1"


class FailureMode(str, Enum):
    CROSS_LINGUAL_MISMATCH = "cross_lingual_grounding_mismatch"
    OUTDATED_CLAUSE = "outdated_pre_amendment_clause"
    HALLUCINATION = "hallucination"
    PARTIAL_ENTAILMENT = "partial_entailment"
    NONE = "none"


# ---------------------------------------------------------------------------
# Core evaluation types
# ---------------------------------------------------------------------------

class LegalQAPair(BaseModel):
    """One annotated Bangla–English Q&A pair from the 150-sample set."""
    id: str = Field(default_factory=lambda: str(uuid4()))
    question: str                           # May be Bangla or English
    answer: str                             # Generated answer (English)
    reference_answer: Optional[str] = None # Gold answer (for recall calc)
    gold_label: Optional[int] = None       # 1 = faithful, 0 = hallucinated (annotated)
    source_language: str = "bn"            # 'bn' | 'en'
    act_reference: Optional[str] = None    # e.g. "Evidence Act 1872, s.3"
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RetrievedClause(BaseModel):
    """A statutory clause retrieved from Qdrant."""
    clause_id: str
    text: str
    act_name: str
    section: str
    language: str = "bn"  # Bangla statutory source
    score: float          # Cosine similarity
    is_amended: bool = False
    amendment_date: Optional[str] = None


class JudgeScore(BaseModel):
    """Single judge LLM faithfulness verdict."""
    judge: JudgeModel
    faithfulness_score: float = Field(ge=0.0, le=1.0)
    entailment_label: int       # 1 = entailed, 0 = not entailed
    reasoning: str
    failure_mode: FailureMode = FailureMode.NONE
    cross_lingual_flag: bool = False
    latency_ms: int = 0


class EvaluationResult(BaseModel):
    """Full evaluation result for one Q&A pair."""
    qa_id: str
    question: str
    answer: str
    retrieved_clauses: List[RetrievedClause]
    judge_scores: List[JudgeScore]

    # Aggregated
    ensemble_score: float = 0.0         # Mean of judge scores
    ensemble_label: int = 0             # Majority vote
    judge_agreement: float = 0.0        # 1 - |score_delta| between judges
    cross_lingual_flag: bool = False
    primary_failure_mode: FailureMode = FailureMode.NONE

    # vs gold annotation
    gold_label: Optional[int] = None
    correct_prediction: Optional[bool] = None


# ---------------------------------------------------------------------------
# Batch evaluation
# ---------------------------------------------------------------------------

class BatchEvalRequest(BaseModel):
    samples: List[LegalQAPair]
    judge_models: List[JudgeModel] = [JudgeModel.GEMINI, JudgeModel.GPT4]
    use_qanun_api: bool = True   # If True, re-query your RAG pipeline live


class BatchEvalResult(BaseModel):
    eval_id: str = Field(default_factory=lambda: str(uuid4()))
    total: int
    evaluated: int
    precision: float
    recall: float
    f1: float
    avg_faithfulness: float
    cross_lingual_rate: float
    failure_mode_distribution: Dict[str, int]
    judge_agreement_avg: float
    results: List[EvaluationResult]


# ---------------------------------------------------------------------------
# Single eval request (for live testing)
# ---------------------------------------------------------------------------

class SingleEvalRequest(BaseModel):
    question: str
    answer: Optional[str] = None          # If None, query Qanun API live
    clauses: Optional[List[RetrievedClause]] = None  # If None, retrieve from Qdrant
    judge_models: List[JudgeModel] = [JudgeModel.GEMINI, JudgeModel.GPT4]


# ---------------------------------------------------------------------------
# Qanun API types (mirrors your existing pipeline contract)
# ---------------------------------------------------------------------------

class QanunRAGResponse(BaseModel):
    answer: str
    retrieved_clauses: List[Dict[str, Any]]
    query: str
    latency_ms: int = 0
