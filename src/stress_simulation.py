"""
Simulate data drift (feature noise), label shift, and concept drift for monitoring demo.
Supports time-aware drift: drift starts at a given year/month and increases by speed (Gradual/Sudden/Shock).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Literal

import numpy as np

logger = logging.getLogger(__name__)

DownturnSpeed = Literal["Gradual", "Sudden", "Shock"]


@dataclass
class DriftParams:
    """Parameters for drift simulation."""

    noise_level: float  # 0–0.20 typical
    downturn_severity: float  # 0–0.08 (0–8%)
    downturn_speed: DownturnSpeed  # Gradual | Sudden | Shock
    random_state: int | None = None
    drift_start_year: int | None = None
    drift_start_month: int | None = None  # 0–11


def _drift_time_factors(
    n: int,
    years: np.ndarray | None,
    months: np.ndarray | None,
    drift_start_year: int | None,
    drift_start_month: int | None,
    speed: DownturnSpeed,
) -> np.ndarray:
    """
    Return per-row factor in [0, 1] for how much drift to apply.
    When years/months and drift start are provided: time-based. Else: drift from 50% of period.
    """
    if n == 0:
        return np.array([])
    if years is not None and drift_start_year is not None:
        t = years.astype(np.float64)
        if months is not None:
            t = t + (months.astype(np.float64) + 1) / 12.0
        t_drift = float(drift_start_year)
        if drift_start_month is not None:
            t_drift += (float(drift_start_month) + 1) / 12.0
        # After drift start: factor ramps or steps
        after = (t >= t_drift).astype(np.float64)
        if speed == "Sudden":
            return after
        if speed == "Gradual":
            # Ramp over ~2 years
            ramp = np.clip((t - t_drift) / 2.0, 0.0, 1.0)
            return after * ramp
        # Shock: spike for ~0.5 years then decay to 0.5
        delta = t - t_drift
        spike = (delta >= 0) & (delta <= 0.5)
        recovery = (delta > 0.5).astype(np.float64) * 0.5
        return np.where(spike, 1.0, recovery)
    # Synthetic time: use row index; drift starts at 50%
    idx = np.arange(n, dtype=np.float64)
    t_drift_idx = n * 0.5
    after = (idx >= t_drift_idx).astype(np.float64)
    if speed == "Sudden":
        return after
    if speed == "Gradual":
        ramp = np.clip((idx - t_drift_idx) / (n * 0.3), 0.0, 1.0)
        return after * ramp
    spike = (idx >= t_drift_idx) & (idx < t_drift_idx + n * 0.1)
    recovery = (idx >= t_drift_idx + n * 0.1).astype(np.float64) * 0.5
    return np.where(spike, 1.0, recovery)


def simulate_drift(
    models: Dict[str, Any],
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_future: np.ndarray,
    y_future: np.ndarray,
    params: DriftParams,
    future_years: np.ndarray | None = None,
    future_months: np.ndarray | None = None,
    model_override: str | None = None,
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Run drift simulation: feature noise -> predict -> time-aware label/concept shift.
    If model_override is set, only that model runs (single-model path for performance).
    Returns dict model_name -> {"y_val", "p_val", "y_future", "p_future"} (arrays).
    """
    if model_override is not None:
        if model_override not in models:
            raise ValueError(f"model_override '{model_override}' not in models: {list(models.keys())}")
        models = {model_override: models[model_override]}
    logger.info(
        "Simulating drift: noise=%.2f severity=%.2f speed=%s drift_start=%s/%s models=%s",
        params.noise_level, params.downturn_severity, params.downturn_speed,
        params.drift_start_year, params.drift_start_month, list(models.keys()),
    )
    X_val_noisy = apply_feature_noise(X_val, params.noise_level, params.random_state)
    X_future_noisy = apply_feature_noise(X_future, params.noise_level, params.random_state)
    n_future = X_future.shape[0]
    time_factors = _drift_time_factors(
        n_future,
        future_years,
        future_months,
        params.drift_start_year,
        params.drift_start_month,
        params.downturn_speed,
    )
    results: Dict[str, Dict[str, np.ndarray]] = {}
    for name, clf in models.items():
        classes = getattr(clf, "classes_", np.array([0, 1]))
        pos_idx = int(np.argmax(classes == 1)) if 1 in classes else 1
        p_val = np.asarray(clf.predict_proba(X_val_noisy)[:, pos_idx]).ravel()
        p_future = np.asarray(clf.predict_proba(X_future_noisy)[:, pos_idx]).ravel()
        p_val = apply_label_shift(p_val, params.downturn_severity)
        p_future = apply_label_shift_per_row(p_future, params.downturn_severity, time_factors)
        p_val = apply_concept_drift(p_val, params.downturn_severity, params.downturn_speed, "validation")
        p_future = apply_concept_drift_per_row(p_future, params.downturn_severity, time_factors)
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
    severity_pct in [0, 0.08]. p_new = clip(p + severity, 0, 1).
    """
    if severity_pct <= 0:
        return y_proba
    return np.clip(y_proba + severity_pct, 0.0, 1.0)


def apply_label_shift_per_row(
    y_proba: np.ndarray,
    severity_pct: float,
    time_factors: np.ndarray,
) -> np.ndarray:
    """Label shift with per-row time factor (for time-aware drift)."""
    if severity_pct <= 0 or len(time_factors) != len(y_proba):
        return y_proba
    shift = severity_pct * time_factors
    return np.clip(y_proba + shift, 0.0, 1.0)


def apply_concept_drift(
    y_proba: np.ndarray,
    severity: float,
    speed: DownturnSpeed,
    segment: str,
) -> np.ndarray:
    """
    Concept drift: increase default probability by segment (validation vs future).
    Used for validation set (uniform); future uses apply_concept_drift_per_row.
    """
    if severity <= 0:
        return y_proba
    # Validation gets lower factor
    factor = 0.3 if segment == "validation" else 1.0
    return np.clip(y_proba + severity * factor, 0.0, 1.0)


def apply_concept_drift_per_row(
    y_proba: np.ndarray,
    severity: float,
    time_factors: np.ndarray,
) -> np.ndarray:
    """Concept drift with per-row time factor (drift accumulates or spikes by row)."""
    if severity <= 0 or len(time_factors) != len(y_proba):
        return y_proba
    shift = severity * time_factors
    return np.clip(y_proba + shift, 0.0, 1.0)
