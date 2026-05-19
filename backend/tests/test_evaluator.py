"""
Unit tests for the faithfulness evaluator.
Run: cd backend && pytest tests/ -v
"""
import asyncio
import json
import pytest
from unittest.mock import AsyncMock, patch, MagicMock

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.models.schemas import (
    FailureMode, JudgeModel, JudgeScore, LegalQAPair, RetrievedClause
)
from app.utils.metrics import compute_metrics, judge_agreement_score


# ── metrics ───────────────────────────────────────────────────────────────

def test_perfect_precision_recall():
    y_true = [1, 1, 0, 0]
    y_pred = [1, 1, 0, 0]
    p, r, f1 = compute_metrics(y_true, y_pred)
    assert p == 1.0 and r == 1.0 and f1 == 1.0

def test_zero_precision_on_all_false_positives():
    y_true = [0, 0]
    y_pred = [1, 1]
    p, r, f1 = compute_metrics(y_true, y_pred)
    assert p == 0.0

def test_partial_metrics():
    y_true = [1, 1, 1, 0]
    y_pred = [1, 0, 1, 0]
    p, r, f1 = compute_metrics(y_true, y_pred)
    assert abs(p - 1.0) < 1e-6      # tp=2, fp=0
    assert abs(r - 2/3) < 1e-6      # tp=2, fn=1
    assert f1 > 0

def test_empty_labels():
    assert compute_metrics([], []) == (0.0, 0.0, 0.0)

def test_judge_agreement_perfect():
    assert judge_agreement_score([0.8, 0.8]) == pytest.approx(1.0)

def test_judge_agreement_max_disagreement():
    assert judge_agreement_score([0.0, 1.0]) == pytest.approx(0.0)

def test_judge_agreement_single():
    assert judge_agreement_score([0.5]) == 1.0


# ── judge response parsing ────────────────────────────────────────────────

from app.services.judge import _parse_judge_response

def test_parse_valid_response():
    raw = json.dumps({
        "faithfulness_score": 0.85,
        "entailment_label": 1,
        "reasoning": "The answer is fully supported by clause 1.",
        "failure_mode": "none",
        "cross_lingual_flag": False,
    })
    score = _parse_judge_response(raw, JudgeModel.GEMINI, latency_ms=200)
    assert score.faithfulness_score == pytest.approx(0.85)
    assert score.entailment_label == 1
    assert score.failure_mode == FailureMode.NONE
    assert not score.cross_lingual_flag
    assert score.latency_ms == 200

def test_parse_cross_lingual_flag():
    raw = json.dumps({
        "faithfulness_score": 0.4,
        "entailment_label": 0,
        "reasoning": "Bangla source, English answer — grounding unclear.",
        "failure_mode": "cross_lingual_grounding_mismatch",
        "cross_lingual_flag": True,
    })
    score = _parse_judge_response(raw, JudgeModel.GPT4, latency_ms=300)
    assert score.failure_mode == FailureMode.CROSS_LINGUAL_MISMATCH
    assert score.cross_lingual_flag is True

def test_parse_markdown_fenced_response():
    raw = "```json\n{\"faithfulness_score\": 0.7, \"entailment_label\": 1, \"reasoning\": \"ok\", \"failure_mode\": \"none\", \"cross_lingual_flag\": false}\n```"
    score = _parse_judge_response(raw, JudgeModel.GEMINI, latency_ms=0)
    assert score.faithfulness_score == pytest.approx(0.7)

def test_parse_unknown_failure_mode_defaults_to_none():
    raw = json.dumps({
        "faithfulness_score": 0.5,
        "entailment_label": 0,
        "reasoning": "...",
        "failure_mode": "unknown_new_mode",
        "cross_lingual_flag": False,
    })
    score = _parse_judge_response(raw, JudgeModel.GEMINI, latency_ms=0)
    assert score.failure_mode == FailureMode.NONE


# ── schema validation ─────────────────────────────────────────────────────

def test_legal_qa_pair_defaults():
    qa = LegalQAPair(question="q", answer="a")
    assert qa.source_language == "bn"
    assert qa.gold_label is None
    assert qa.id  # auto-generated

def test_retrieved_clause_defaults():
    c = RetrievedClause(
        clause_id="c1", text="text", act_name="Evidence Act",
        section="101", score=0.92
    )
    assert c.language == "bn"
    assert not c.is_amended
