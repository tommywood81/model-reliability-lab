"""
Collect metrics for each model at 0% and 30% noise, 0% and 30% default-rate shift,
for both time windows (Validation 2015-2016, Future 2017-2018). Writes to
experiments/model_results_collected.txt.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# Project root on path so imports work when run from repo root or experiments/
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_loader import load_lending_club_data, temporal_split
from metrics import compute_metrics
from models import LogisticModel, MLPModel, XGBoostModel
from preprocessing import train_val_future_matrices
from stress import apply_default_rate_shift, apply_feature_noise


RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

OUTPUT_FILE = Path(__file__).resolve().parent / "model_results_collected.txt"

# Stress levels: (noise_pct, default_shift_pct) -> (noise_level, shift_value)
NOISE_LEVELS = (0.0, 0.30)   # 0%, 30%
SHIFT_LEVELS = (0.0, 0.30)   # 0%, 30% (probabilities shifted up, then clipped to 1)

TIME_WINDOWS = [
    ("Validation (2015-2016)", "X_val", "y_val"),
    ("Future (2017-2018)", "X_future", "y_future"),
]

MODELS_CONFIG = [
    ("Logistic Regression", "scaled", LogisticModel()),
    ("MLP (Neural Network)", "scaled", MLPModel()),
    ("XGBoost", "raw", XGBoostModel()),
]


def run():
    print("Loading data...")
    df = load_lending_club_data(n_samples=200_000)
    train_df, val_df, future_df = temporal_split(df)
    print("Preprocessing (scaled + raw)...")
    artifacts_scaled, arrays_scaled = train_val_future_matrices(
        train_df, val_df, future_df, scale_numeric=True
    )
    artifacts_raw, arrays_raw = train_val_future_matrices(
        train_df, val_df, future_df, scale_numeric=False
    )
    artifacts_by_kind = {"scaled": artifacts_scaled, "raw": artifacts_raw}
    arrays_by_kind = {"scaled": arrays_scaled, "raw": arrays_raw}

    print("Training models...")
    X_train_s = arrays_scaled["X_train"]
    y_train = arrays_scaled["y_train"]
    X_train_r = arrays_raw["X_train"]
    log_reg = LogisticModel().fit(X_train_s, y_train)
    mlp = MLPModel().fit(X_train_s, y_train)
    xgb = XGBoostModel().fit(X_train_r, y_train)
    models = {
        "Logistic Regression": ("scaled", log_reg),
        "MLP (Neural Network)": ("scaled", mlp),
        "XGBoost": ("raw", xgb),
    }

    lines = []
    lines.append("Model Reliability Lab – collected results")
    lines.append("=" * 60)
    lines.append("Stress levels: noise in {0%, 30%}, default-rate shift in {0%, 30%}")
    lines.append("Time windows: Validation (2015-2016), Future (2017-2018)")
    lines.append("")

    for model_name, (kind, model) in models.items():
        lines.append(f"--- {model_name} ---")
        artifacts = artifacts_by_kind[kind]
        arrays = arrays_by_kind[kind]

        for window_label, X_key, y_key in TIME_WINDOWS:
            X = arrays[X_key]
            y = arrays[y_key]
            lines.append(f"  {window_label}")

            for noise_level in NOISE_LEVELS:
                for shift_value in SHIFT_LEVELS:
                    X_stress = apply_feature_noise(
                        X, artifacts.numeric_indices, noise_level=noise_level
                    )
                    proba = model.predict_proba(X_stress)
                    proba = apply_default_rate_shift(proba, shift=shift_value)
                    m = compute_metrics(y, proba)
                    lines.append(
                        f"    noise={noise_level:.0%} shift={shift_value:.0%} -> "
                        f"ROC_AUC={m['roc_auc']:.4f} PR_AUC={m['pr_auc']:.4f} "
                        f"Brier={m['brier']:.4f} ExpLoss={m['expected_loss']:.4f} "
                        f"default_rate={m['default_rate']:.4f}"
                    )
            lines.append("")

    out_path = OUTPUT_FILE
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines)
    out_path.write_text(text, encoding="utf-8")
    print(f"Results written to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(run())
