"""Quick pipeline smoke test: load data, preprocess, train one model, metrics, stress. Exits in <60s."""
from __future__ import annotations

import sys

from data_loader import load_lending_club_data, temporal_split
from metrics import compute_metrics
from models import LogisticModel
from preprocessing import train_val_future_matrices
from stress import apply_default_rate_shift, apply_feature_noise

SMOKE_SAMPLES = 15_000


def main() -> int:
    print("Loading data (small sample)...")
    df = load_lending_club_data(n_samples=SMOKE_SAMPLES)
    train_df, val_df, future_df = temporal_split(df)
    print("Preprocessing...")
    artifacts, arrays = train_val_future_matrices(
        train_df, val_df, future_df, scale_numeric=True
    )
    X_train, y_train = arrays["X_train"], arrays["y_train"]
    X_val, y_val = arrays["X_val"], arrays["y_val"]
    print("Training logistic model...")
    model = LogisticModel().fit(X_train, y_train)
    proba = model.predict_proba(X_val)
    m = compute_metrics(y_val, proba)
    print("Metrics:", {k: round(v, 4) for k, v in m.items()})
    X_stress = apply_feature_noise(X_val, artifacts.numeric_indices, noise_level=0.1)
    proba_stress = apply_default_rate_shift(model.predict_proba(X_stress), shift=0.02)
    m2 = compute_metrics(y_val, proba_stress)
    print("After stress:", {k: round(v, 4) for k, v in m2.items()})
    print("Smoke OK.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
