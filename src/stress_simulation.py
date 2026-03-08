"""
Simulate data drift (feature noise), label shift, and concept drift for monitoring demo.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Literal

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class DriftParams:
    """Parameters for drift simulation."""

    noise_level: float  # 0–0.30
    downturn_severity: float  # 0–0.30
    downturn_speed: Literal["Gradual", "Moderate", "Sudden"]
    random_state: int | None = None


def simulate_drift(
    models: Dict[str, Any],
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_future: np.ndarray,
    y_future: np.ndarray,
    params: DriftParams,
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Run full drift simulation: feature noise -> predict -> label/concept shift on probs.
    Returns dict model_name -> {"y_val", "p_val", "y_future", "p_future"} (arrays).
    Only recompute when params change; cache result in caller (e.g. session_state).
    """
    logger.info("Simulating drift: noise=%.2f severity=%.2f speed=%s", params.noise_level, params.downturn_severity, params.downturn_speed)
    X_val_noisy = apply_feature_noise(X_val, params.noise_level, params.random_state)
    X_future_noisy = apply_feature_noise(X_future, params.noise_level, params.random_state)
    results: Dict[str, Dict[str, np.ndarray]] = {}
    for name, clf in models.items():
        # Use P(positive class=1); handle class ordering
        classes = getattr(clf, "classes_", np.array([0, 1]))
        pos_idx = int(np.argmax(classes == 1)) if 1 in classes else 1
        p_val = np.asarray(clf.predict_proba(X_val_noisy)[:, pos_idx]).ravel()
        p_future = np.asarray(clf.predict_proba(X_future_noisy)[:, pos_idx]).ravel()
        p_val = apply_label_shift(p_val, params.downturn_severity)
        p_future = apply_label_shift(p_future, params.downturn_severity)
        p_val = apply_concept_drift(p_val, params.downturn_severity, params.downturn_speed, "validation")
        p_future = apply_concept_drift(p_future, params.downturn_severity, params.downturn_speed, "future")
        # Ensure probabilities stay in [0, 1] for Brier/accuracy
        p_val = np.clip(np.asarray(p_val, dtype=np.float64), 0.0, 1.0)
        p_future = np.clip(np.asarray(p_future, dtype=np.float64), 0.0, 1.0)
        results[name] = {
            "y_val": np.asarray(y_val).ravel(),
            "p_val": p_val,
            "y_future": np.asarray(y_future).ravel(),
            "p_future": p_future,
        }
    return results


def apply_feature_noise(
    X: np.ndarray,
    noise_pct: float,
    random_state: int | None = None,
) -> np.ndarray:
    """
    Data drift: X_noisy = X + N(0, noise * std(feature)).
    Uses NumPy only (no DataFrame). When noise_pct=0 returns X without copy.
    """
    if noise_pct <= 0:
        return X
    rng = np.random.default_rng(random_state)
    std = np.std(X, axis=0, ddof=0)
    std = np.where(std == 0, 1.0, std)
    noise = noise_pct * std * rng.standard_normal(X.shape)
    return np.asarray(X, dtype=np.float64) + noise


def apply_label_shift(
    y_proba: np.ndarray,
    severity_pct: float,
) -> np.ndarray:
    """
    Label shift / economic downturn: increase probability of positive class.
    severity_pct in [0, 0.30]. p_new = clip(p + severity, 0, 1).
    """
    if severity_pct <= 0:
        return y_proba
    return np.clip(y_proba + severity_pct, 0.0, 1.0)


def apply_concept_drift(
    y_proba: np.ndarray,
    severity: float,
    speed: Literal["Gradual", "Moderate", "Sudden"],
    segment: str,
) -> np.ndarray:
    """
    Concept drift: increase default probability with a time factor by segment.
    segment in ("train", "validation", "future"). Future gets highest factor.
    """
    if severity <= 0:
        return y_proba
    time_factors = {"Gradual": (0.2, 0.5, 1.0), "Moderate": (0.3, 0.7, 1.0), "Sudden": (0.1, 0.3, 1.0)}
    tf = time_factors[speed]
    idx = 0 if segment == "train" else (1 if segment == "validation" else 2)
    factor = tf[idx]
    shift = severity * factor
    return np.clip(y_proba + shift, 0.0, 1.0)
