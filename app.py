from __future__ import annotations

import numpy as np
import streamlit as st

from data_loader import load_lending_club_data, temporal_split
from metrics import compute_metrics, plot_calibration_curve, plot_roc_curve
from models import LogisticModel, MLPModel, XGBoostModel
from preprocessing import train_val_future_matrices
from stress import apply_default_rate_shift, apply_feature_noise


RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


@st.cache_data(show_spinner=True)
def load_and_prepare_data():
    df = load_lending_club_data()
    train_df, val_df, future_df = temporal_split(df)

    # Scaled numeric features for Logistic Regression and MLP
    artifacts_scaled, arrays_scaled = train_val_future_matrices(
        train_df, val_df, future_df, scale_numeric=True
    )

    # Raw numeric features for XGBoost
    artifacts_raw, arrays_raw = train_val_future_matrices(
        train_df, val_df, future_df, scale_numeric=False
    )

    return (train_df, val_df, future_df), (artifacts_scaled, arrays_scaled), (
        artifacts_raw,
        arrays_raw,
    )


@st.cache_resource(show_spinner=True)
def train_models(arrays_scaled, arrays_raw):
    X_train_scaled = arrays_scaled["X_train"]
    y_train = arrays_scaled["y_train"]

    X_train_raw = arrays_raw["X_train"]

    log_reg = LogisticModel().fit(X_train_scaled, y_train)
    mlp = MLPModel().fit(X_train_scaled, y_train)
    xgb = XGBoostModel().fit(X_train_raw, y_train)

    return {
        "Logistic Regression": log_reg,
        "MLP (Neural Network)": mlp,
        "XGBoost": xgb,
    }


def main() -> None:
    st.set_page_config(
        page_title="Model Reliability Lab",
        layout="wide",
    )

    st.title("Model Reliability Lab")
    st.markdown(
        "Stress‑test credit risk models under temporal and synthetic distribution shift."
    )

    (_, val_df, future_df), (artifacts_scaled, arrays_scaled), (
        artifacts_raw,
        arrays_raw,
    ) = load_and_prepare_data()

    models = train_models(arrays_scaled, arrays_raw)

    # Sidebar controls
    st.sidebar.header("Controls")
    model_name = st.sidebar.selectbox(
        "Model", list(models.keys()), index=0
    )
    time_window = st.sidebar.selectbox(
        "Time window",
        ["Validation (2015–2016)", "Future (2017–2018)"],
        index=0,
    )
    noise_pct = st.sidebar.slider(
        "Feature noise level (%)",
        min_value=0,
        max_value=30,
        value=0,
        step=5,
        help="Gaussian noise on numeric features after preprocessing.",
    )
    default_shift_pct = st.sidebar.slider(
        "Default rate shift (+%)",
        min_value=0.0,
        max_value=5.0,
        value=0.0,
        step=0.5,
        help="Upward shift in predicted default probabilities.",
    )

    noise_level = noise_pct / 100.0
    default_shift = default_shift_pct / 100.0

    # Select appropriate matrices and preprocessing artifacts per model
    if model_name in ("Logistic Regression", "MLP (Neural Network)"):
        arrays = arrays_scaled
        artifacts = artifacts_scaled
    else:
        arrays = arrays_raw
        artifacts = artifacts_raw

    if time_window.startswith("Validation"):
        X_eval = arrays["X_val"]
        y_eval = arrays["y_val"]
    else:
        X_eval = arrays["X_future"]
        y_eval = arrays["y_future"]

    X_stress = apply_feature_noise(
        X_eval, artifacts.numeric_indices, noise_level=noise_level
    )

    model = models[model_name]
    proba = model.predict_proba(X_stress)
    proba_stressed = apply_default_rate_shift(proba, shift=default_shift)

    m = compute_metrics(y_eval, proba_stressed)

    # Top metrics row
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("ROC AUC", f"{m['roc_auc']:.3f}")
    col2.metric("PR AUC", f"{m['pr_auc']:.3f}")
    col3.metric("Brier Score", f"{m['brier']:.3f}")
    col4.metric("Expected Loss", f"{m['expected_loss']:.3f}")

    st.markdown(
        f"**Actual default rate** in this window: **{m['default_rate']:.3f}**"
    )

    # Plots
    roc_fig = plot_roc_curve(y_eval, proba_stressed)
    calib_fig = plot_calibration_curve(y_eval, proba_stressed)

    top_col, bottom_col = st.columns(2)
    with top_col:
        st.pyplot(roc_fig, clear_figure=True)
    with bottom_col:
        st.pyplot(calib_fig, clear_figure=True)

    with st.expander("Current configuration details"):
        st.write(
            {
                "model": model_name,
                "time_window": time_window,
                "noise_level_pct": noise_pct,
                "default_shift_pct": default_shift_pct,
                "n_validation": int(len(val_df)),
                "n_future": int(len(future_df)),
            }
        )


if __name__ == "__main__":
    main()

