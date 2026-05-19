"""Precision, recall, F1 and other eval metrics."""
from __future__ import annotations

from typing import List, Tuple


def compute_metrics(
    y_true: List[int],
    y_pred: List[int],
) -> Tuple[float, float, float]:
    """Binary precision / recall / F1 for faithfulness labels."""
    if not y_true:
        return 0.0, 0.0, 0.0

    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return precision, recall, f1


def judge_agreement_score(scores: List[float]) -> float:
    """Returns 1.0 for perfect agreement, lower for disagreement."""
    if len(scores) < 2:
        return 1.0
    return 1.0 - (max(scores) - min(scores))
