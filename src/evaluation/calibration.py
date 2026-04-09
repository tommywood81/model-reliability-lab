"""
Calibration curve (reliability diagram) for model probability assessment.
Reuses existing predictions; does not recompute model inference.
"""
from __future__ import annotations

from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve


def compute_calibration_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute bin averages of predicted probability and observed outcome.
    Returns (prob_true, prob_pred) for reliability diagram.
    """
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_prob = np.asarray(y_prob, dtype=np.float64).ravel()
    y_prob = np.clip(y_prob, 0.0, 1.0)
    prob_true, prob_pred = calibration_curve(
        y_true,
        y_prob,
        n_bins=n_bins,
        strategy="uniform",
    )
    return prob_true, prob_pred


def compute_calibration_from_predictions(
    y_true: np.ndarray,
    predictions: Dict[str, np.ndarray],
    n_bins: int = 10,
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Compute calibration curves from precomputed predictions.
    Reuses existing predictions; no model inference.

    Args:
        y_true: Ground truth labels.
        predictions: Dict of model_name -> y_prob (1D array).
        n_bins: Number of bins for calibration curve.

    Returns:
        Dict of model_name -> {"prob_true": array, "prob_pred": array}
    """
    result: Dict[str, Dict[str, np.ndarray]] = {}
    y_true = np.asarray(y_true).ravel()
    for name, y_prob in predictions.items():
        y_prob = np.asarray(y_prob, dtype=np.float64).ravel()
        if y_prob.shape[0] != y_true.shape[0]:
            continue
        if y_prob.min() < -1e-9 or y_prob.max() > 1.0 + 1e-9:
            y_prob = np.clip(y_prob, 0.0, 1.0)
        prob_true, prob_pred = compute_calibration_curve(y_true, y_prob, n_bins)
        result[name] = {"prob_true": prob_true, "prob_pred": prob_pred}
    return result


def plot_calibration_curves(
    calibration_data: Dict[str, Dict[str, np.ndarray]],
    figsize: Tuple[float, float] = (7, 5),
):
    """
    Plot calibration curves (reliability diagram).
    Uses existing calibration data; no recomputation.

    Args:
        calibration_data: Dict of model_name -> {"prob_true", "prob_pred"}
        figsize: Figure size (width, height).

    Returns:
        matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=figsize)
    colors = {"Logistic Regression": "#1f77b4", "MLP": "#ff7f0e", "XGBoost": "#2ca02c"}
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect calibration")
    for name, data in calibration_data.items():
        prob_true = data["prob_true"]
        prob_pred = data["prob_pred"]
        color = colors.get(name, None)
        ax.plot(prob_pred, prob_true, "s-", color=color, label=name)
    ax.set_xlabel("Predicted Probability")
    ax.set_ylabel("Observed Frequency")
    ax.set_title("Model Calibration (Reliability Diagram)")
    ax.legend(loc="lower right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig
