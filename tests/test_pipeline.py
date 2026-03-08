from __future__ import annotations

import numpy as np

from data_loader import load_lending_club_data, temporal_split
from metrics import compute_metrics
from models import LogisticModel, MLPModel, XGBoostModel
from preprocessing import train_val_future_matrices
from stress import apply_default_rate_shift, apply_feature_noise


def test_data_loading_and_splits():
    """Data loads, target exists, and temporal splits are non-empty."""
    df = load_lending_club_data(n_samples=20_000)
    assert not df.empty
    assert "target_default" in df.columns

    train_df, val_df, future_df = temporal_split(df)
    assert not train_df.empty
    assert not val_df.empty
    assert not future_df.empty


def _small_matrices():
    df = load_lending_club_data(n_samples=20_000)
    train_df, val_df, future_df = temporal_split(df)
    artifacts_scaled, arrays_scaled = train_val_future_matrices(
        train_df, val_df, future_df, scale_numeric=True
    )
    artifacts_raw, arrays_raw = train_val_future_matrices(
        train_df, val_df, future_df, scale_numeric=False
    )
    return artifacts_scaled, arrays_scaled, artifacts_raw, arrays_raw


def test_models_train_and_predict_shapes():
    """Each model trains and produces probability outputs in [0, 1]."""
    artifacts_scaled, arrays_scaled, artifacts_raw, arrays_raw = _small_matrices()

    X_train_scaled = arrays_scaled["X_train"]
    y_train = arrays_scaled["y_train"]
    X_val_scaled = arrays_scaled["X_val"]

    X_train_raw = arrays_raw["X_train"]
    X_val_raw = arrays_raw["X_val"]

    # Use a subset for speed
    n_train = min(5000, X_train_scaled.shape[0])
    X_train_scaled_sub = X_train_scaled[:n_train]
    X_train_raw_sub = X_train_raw[:n_train]
    y_train_sub = y_train[:n_train]

    log_reg = LogisticModel().fit(X_train_scaled_sub, y_train_sub)
    mlp = MLPModel(n_epochs=3).fit(X_train_scaled_sub, y_train_sub)
    xgb = XGBoostModel(n_estimators=100).fit(X_train_raw_sub, y_train_sub)

    for model, X_eval in [
        (log_reg, X_val_scaled),
        (mlp, X_val_scaled),
        (xgb, X_val_raw),
    ]:
        proba = model.predict_proba(X_eval)
        assert proba.shape[0] == X_eval.shape[0]
        assert np.all(proba >= 0.0) and np.all(proba <= 1.0)

    # Smoke-test metrics on one model
    metrics = compute_metrics(arrays_scaled["y_val"], log_reg.predict_proba(X_val_scaled))
    for key in ["roc_auc", "pr_auc", "brier", "expected_loss", "default_rate"]:
        assert key in metrics


def test_stress_transforms_preserve_shape_and_bounds():
    """Stress functions preserve shapes and keep probabilities in-bounds."""
    artifacts_scaled, arrays_scaled, _, _ = _small_matrices()
    X_val = arrays_scaled["X_val"]

    X_noisy = apply_feature_noise(X_val, artifacts_scaled.numeric_indices, noise_level=0.3)
    assert X_noisy.shape == X_val.shape

    proba = np.linspace(0.0, 1.0, num=100)
    proba_shifted = apply_default_rate_shift(proba, shift=0.05)
    assert proba_shifted.shape == proba.shape
    assert np.all(proba_shifted >= 0.0) and np.all(proba_shifted <= 1.0)

