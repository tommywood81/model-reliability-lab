"""
Drift detection: Brier thresholds, PSI, KL divergence, default rate monitoring.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from src.config import BRIER_P95_INVESTIGATE, BRIER_P99_RETRAIN, PSI_MODERATE, PSI_STABLE


def brier_thresholds(
    brier_scores_validation: np.ndarray,
) -> Tuple[float, float]:
    """
    Compute 95th and 99th percentile of validation Brier scores.
    Returns (investigate_threshold, retrain_threshold).
    """
    p95 = np.percentile(brier_scores_validation, 95)
    p99 = np.percentile(brier_scores_validation, 99)
    return float(p95), float(p99)


def drift_alert(
    current_brier: float,
    investigate_threshold: float,
    retrain_threshold: float,
) -> str:
    """Return status: Stable, Investigate Drift, or Retrain Recommended."""
    if current_brier >= retrain_threshold:
        return "Retrain Recommended"
    if current_brier >= investigate_threshold:
        return "Investigate Drift"
    return "Stable"


def population_stability_index(
    base: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
) -> float:
    """
    PSI between base and current distribution. Bins from base percentiles.
    """
    breakpoints = np.percentile(base, np.linspace(0, 100, n_bins + 1)[1:-1])
    breakpoints = np.unique(breakpoints)
    if len(breakpoints) < 2:
        breakpoints = np.percentile(base, [25, 50, 75])
    bins = np.concatenate([[-np.inf], breakpoints, [np.inf]])
    p_base, _ = np.histogram(base, bins=bins)
    p_current, _ = np.histogram(current, bins=bins)
    p_base = (p_base + 1e-6) / (p_base.sum() + 1e-6 * len(p_base))
    p_current = (p_current + 1e-6) / (p_current.sum() + 1e-6 * len(p_current))
    psi = np.sum((p_current - p_base) * np.log(p_current / p_base))
    return float(psi)


def psi_status(psi: float) -> str:
    """Return status for display: Stable (PSI < 0.1), Moderate drift (0.1–0.2), Severe drift (≥ 0.2)."""
    if psi < PSI_STABLE:
        return "Stable"
    if psi < PSI_MODERATE:
        return "Moderate drift"
    return "Severe drift"


def psi_per_feature(
    train_df,
    future_df,
    feature_cols: list,
    top_n: int = 10,
) -> list[tuple[str, float]]:
    """
    Compute PSI for each feature (train vs future). Return top N by PSI descending.
    """
    import pandas as pd
    results: list[tuple[str, float]] = []
    for col in feature_cols:
        if col not in train_df.columns or col not in future_df.columns:
            continue
        base = train_df[col].dropna().values
        curr = future_df[col].dropna().values
        if len(base) < 2 or len(curr) < 2:
            continue
        try:
            psi = population_stability_index(base, curr)
            results.append((col, psi))
        except Exception:
            continue
    results.sort(key=lambda x: -x[1])
    return results[:top_n]


def kl_divergence(base: np.ndarray, current: np.ndarray, n_bins: int = 20) -> float:
    """KL(base || current) using binned histograms."""
    breakpoints = np.percentile(np.concatenate([base, current]), np.linspace(0, 100, n_bins + 1)[1:-1])
    breakpoints = np.unique(breakpoints)
    if len(breakpoints) < 2:
        return 0.0
    bins = np.concatenate([[-np.inf], breakpoints, [np.inf]])
    p_base, _ = np.histogram(base, bins=bins)
    p_current, _ = np.histogram(current, bins=bins)
    p_base = (p_base + 1e-10) / (p_base.sum() + 1e-10 * len(p_base))
    p_current = (p_current + 1e-10) / (p_current.sum() + 1e-10 * len(p_current))
    return float(np.sum(p_base * (np.log(p_base + 1e-10) - np.log(p_current + 1e-10))))
