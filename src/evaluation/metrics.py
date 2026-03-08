"""
Compute ROC AUC, PR AUC, Brier score and rolling metrics for monitoring.
"""
from __future__ import annotations

import logging
from typing import Any, Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)

logger = logging.getLogger(__name__)


def safe_brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """
    Brier score with defensive checks. Brier = mean((y_prob - y_true)^2).
    Uses sklearn.metrics.brier_score_loss(y_true, y_prob).
    Clips probabilities to [0, 1] to avoid invalid inputs.
    """
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_prob = np.asarray(y_prob, dtype=np.float64).ravel()
    if y_true.shape[0] != y_prob.shape[0]:
        raise ValueError(
            f"y_true and y_prob length mismatch: {y_true.shape[0]} vs {y_prob.shape[0]}"
        )
    y_prob = np.clip(y_prob, 0.0, 1.0)
    return float(brier_score_loss(y_true, y_prob))


def compute_metrics(y_true: np.ndarray, y_proba: np.ndarray) -> Dict[str, float]:
    """ROC AUC, PR AUC, Brier score."""
    return {
        "roc_auc": roc_auc_score(y_true, y_proba),
        "pr_auc": average_precision_score(y_true, y_proba),
        "brier": safe_brier_score(y_true, y_proba),
    }


def evaluate_models(
    models: Dict[str, Any],
    X: np.ndarray,
    y: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    """
    Evaluate all models on (X, y). Returns dict of model_name -> {brier, accuracy}.
    Predictions use predict_proba(X)[:, 1] for binary classification.
    """
    result: Dict[str, Dict[str, float]] = {}
    y = np.asarray(y).ravel()
    for name, clf in models.items():
        try:
            proba = clf.predict_proba(X)
            classes = getattr(clf, "classes_", np.array([0, 1]))
            pos_idx = int(np.argmax(classes == 1)) if 1 in classes else 1
            y_prob = proba[:, pos_idx]
        except Exception as e:
            logger.warning("Model %s predict_proba failed: %s", name, e)
            result[name] = {"brier": float("nan"), "accuracy": float("nan")}
            continue
        y_prob = np.asarray(y_prob).ravel()
        if y_prob.shape[0] != y.shape[0]:
            logger.warning("Model %s prediction length mismatch", name)
            result[name] = {"brier": float("nan"), "accuracy": float("nan")}
            continue
        brier = safe_brier_score(y, y_prob)
        y_pred = (y_prob >= 0.5).astype(np.int32)
        acc = float(accuracy_score(y, y_pred))
        result[name] = {"brier": brier, "accuracy": acc}
    return result


def rolling_brier_scores(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    window: int,
) -> np.ndarray:
    """
    Compute Brier score in rolling windows (vectorized).
    Brier = mean((p - y)^2) per window. Returns one value per window.
    """
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_proba = np.asarray(y_proba, dtype=np.float64).ravel()
    n = len(y_true)
    if n < window or window < 1:
        return np.array([brier_score_loss(y_true, y_proba)])
    n_windows = n - window + 1
    err = (y_proba - y_true) ** 2
    briers = np.lib.stride_tricks.sliding_window_view(err, window).mean(axis=1)
    return briers.astype(np.float64)
