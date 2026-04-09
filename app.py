from __future__ import annotations

import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

from data_loader import load_lending_club_data, temporal_split
from metrics import compute_metrics
from models import LogisticModel, MLPModel, XGBoostModel
from preprocessing import train_val_future_matrices
from stress import apply_default_rate_shift, apply_feature_noise
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve


RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

NOISE_LEVELS_PCT = [0, 5, 10, 15, 20, 25, 30]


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


@st.cache_data(show_spinner=True)
def compute_degradation_curve(
    time_window_key: str,
    X_scaled: np.ndarray,
    y_eval: np.ndarray,
    X_raw: np.ndarray,
    num_idx_scaled: np.ndarray,
    num_idx_raw: np.ndarray,
    model_logistic,
    model_mlp,
    model_xgb,
):
    """ROC AUC at each noise level for all three models. Cached by time window + data."""
    noise_levels = [pct / 100.0 for pct in NOISE_LEVELS_PCT]
    auc_log, auc_mlp, auc_xgb = [], [], []
    for nl in noise_levels:
        X_s_noisy = apply_feature_noise(X_scaled, num_idx_scaled, noise_level=nl)
        X_r_noisy = apply_feature_noise(X_raw, num_idx_raw, noise_level=nl)
        auc_log.append(compute_metrics(y_eval, model_logistic.predict_proba(X_s_noisy))["roc_auc"])
        auc_mlp.append(compute_metrics(y_eval, model_mlp.predict_proba(X_s_noisy))["roc_auc"])
        auc_xgb.append(compute_metrics(y_eval, model_xgb.predict_proba(X_r_noisy))["roc_auc"])
    return NOISE_LEVELS_PCT, auc_log, auc_mlp, auc_xgb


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

    # Sidebar controls (no model dropdown)
    st.sidebar.header("Controls")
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
        min_value=0,
        max_value=30,
        value=0,
        step=5,
        help="Upward shift in predicted default probabilities.",
    )

    noise_level = noise_pct / 100.0
    default_shift = default_shift_pct / 100.0

    if time_window.startswith("Validation"):
        X_scaled = arrays_scaled["X_val"]
        X_raw = arrays_raw["X_val"]
        y_eval = arrays_scaled["y_val"]
    else:
        X_scaled = arrays_scaled["X_future"]
        X_raw = arrays_raw["X_future"]
        y_eval = arrays_scaled["y_future"]

    # Apply stress to eval features (both scaled and raw)
    X_scaled_stress = apply_feature_noise(
        X_scaled, artifacts_scaled.numeric_indices, noise_level=noise_level
    )
    X_raw_stress = apply_feature_noise(
        X_raw, artifacts_raw.numeric_indices, noise_level=noise_level
    )

    # Predictions for all three models under stress
    proba_log = apply_default_rate_shift(
        models["Logistic Regression"].predict_proba(X_scaled_stress), shift=default_shift
    )
    proba_mlp = apply_default_rate_shift(
        models["MLP (Neural Network)"].predict_proba(X_scaled_stress), shift=default_shift
    )
    proba_xgb = apply_default_rate_shift(
        models["XGBoost"].predict_proba(X_raw_stress), shift=default_shift
    )

    # Baseline: noise=0, shift=0 for all models
    X_scaled_baseline = apply_feature_noise(
        X_scaled, artifacts_scaled.numeric_indices, noise_level=0.0
    )
    X_raw_baseline = apply_feature_noise(
        X_raw, artifacts_raw.numeric_indices, noise_level=0.0
    )
    proba_log_base = apply_default_rate_shift(
        models["Logistic Regression"].predict_proba(X_scaled_baseline), shift=0.0
    )
    proba_mlp_base = apply_default_rate_shift(
        models["MLP (Neural Network)"].predict_proba(X_scaled_baseline), shift=0.0
    )
    proba_xgb_base = apply_default_rate_shift(
        models["XGBoost"].predict_proba(X_raw_baseline), shift=0.0
    )

    m_log = compute_metrics(y_eval, proba_log)
    m_mlp = compute_metrics(y_eval, proba_mlp)
    m_xgb = compute_metrics(y_eval, proba_xgb)
    m_log_base = compute_metrics(y_eval, proba_log_base)
    m_mlp_base = compute_metrics(y_eval, proba_mlp_base)
    m_xgb_base = compute_metrics(y_eval, proba_xgb_base)

    # Metrics panel: bar charts comparing all three models (stressed vs baseline delta)
    model_names = ["Logistic Regression", "MLP", "XGBoost"]
    metrics_data = {
        "ROC AUC": {
            "stressed": [m_log["roc_auc"], m_mlp["roc_auc"], m_xgb["roc_auc"]],
            "delta": [m_log["roc_auc"] - m_log_base["roc_auc"], m_mlp["roc_auc"] - m_mlp_base["roc_auc"], m_xgb["roc_auc"] - m_xgb_base["roc_auc"]],
        },
        "PR AUC": {
            "stressed": [m_log["pr_auc"], m_mlp["pr_auc"], m_xgb["pr_auc"]],
            "delta": [m_log["pr_auc"] - m_log_base["pr_auc"], m_mlp["pr_auc"] - m_mlp_base["pr_auc"], m_xgb["pr_auc"] - m_xgb_base["pr_auc"]],
        },
        "Brier Score": {
            "stressed": [m_log["brier"], m_mlp["brier"], m_xgb["brier"]],
            "delta": [m_log["brier"] - m_log_base["brier"], m_mlp["brier"] - m_mlp_base["brier"], m_xgb["brier"] - m_xgb_base["brier"]],
        },
        "Expected Loss": {
            "stressed": [m_log["expected_loss"], m_mlp["expected_loss"], m_xgb["expected_loss"]],
            "delta": [m_log["expected_loss"] - m_log_base["expected_loss"], m_mlp["expected_loss"] - m_mlp_base["expected_loss"], m_xgb["expected_loss"] - m_xgb_base["expected_loss"]],
        },
    }
    fig_metrics, axes = plt.subplots(2, 2, figsize=(10, 6))
    axes = axes.flatten()
    colors = ["#2ecc71", "#3498db", "#9b59b6"]
    x = np.arange(len(model_names))
    width = 0.5
    for ax, (metric_name, data) in zip(axes, metrics_data.items()):
        bars = ax.bar(x, data["stressed"], width=width, color=colors, edgecolor="black", linewidth=0.5)
        ax.set_ylabel(metric_name)
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=15, ha="right")
        for i, (bar, d) in enumerate(zip(bars, data["delta"])):
            sgn = "+" if d >= 0 else ""
            ax.annotate(f"Δ{sgn}{d:.3f}", xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()), xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=9)
        ax.grid(alpha=0.3, axis="y")
    fig_metrics.suptitle("Model Metrics Under Stress (Δ = stressed − baseline)", fontsize=12)
    fig_metrics.tight_layout()
    st.pyplot(fig_metrics, clear_figure=True)
    st.caption("Delta = stressed − baseline. ROC/PR AUC: ↓ is degradation. Brier & Expected Loss: ↑ is worsening.")
    st.markdown(f"**Actual default rate** in this window: **{m_log['default_rate']:.3f}**")

    # ROC curve: all 3 models on one chart
    fpr_log, tpr_log, _ = roc_curve(y_eval, proba_log)
    fpr_mlp, tpr_mlp, _ = roc_curve(y_eval, proba_mlp)
    fpr_xgb, tpr_xgb, _ = roc_curve(y_eval, proba_xgb)
    roc_fig, roc_ax = plt.subplots(figsize=(6, 4))
    roc_ax.plot(fpr_log, tpr_log, label=f"Logistic Regression (AUC={m_log['roc_auc']:.3f})")
    roc_ax.plot(fpr_mlp, tpr_mlp, label=f"MLP (AUC={m_mlp['roc_auc']:.3f})")
    roc_ax.plot(fpr_xgb, tpr_xgb, label=f"XGBoost (AUC={m_xgb['roc_auc']:.3f})")
    roc_ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")
    roc_ax.set_xlabel("False Positive Rate")
    roc_ax.set_ylabel("True Positive Rate")
    roc_ax.set_title("ROC Curve Comparison Under Stress")
    roc_ax.legend(loc="lower right")
    roc_ax.grid(alpha=0.3)
    roc_fig.tight_layout()
    st.pyplot(roc_fig, clear_figure=True)

    # Calibration curve: all 3 models on one chart
    pt_log, pp_log = calibration_curve(y_eval, proba_log, n_bins=10, strategy="quantile")
    pt_mlp, pp_mlp = calibration_curve(y_eval, proba_mlp, n_bins=10, strategy="quantile")
    pt_xgb, pp_xgb = calibration_curve(y_eval, proba_xgb, n_bins=10, strategy="quantile")
    calib_fig, calib_ax = plt.subplots(figsize=(6, 4))
    calib_ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    calib_ax.plot(pp_log, pt_log, marker="o", label="Logistic Regression")
    calib_ax.plot(pp_mlp, pt_mlp, marker="s", label="MLP")
    calib_ax.plot(pp_xgb, pt_xgb, marker="^", label="XGBoost")
    calib_ax.set_xlabel("Predicted probability")
    calib_ax.set_ylabel("Observed default rate")
    calib_ax.set_title("Calibration Under Distribution Shift")
    calib_ax.legend(loc="upper left")
    calib_ax.grid(alpha=0.3)
    calib_fig.tight_layout()
    st.pyplot(calib_fig, clear_figure=True)

    # Model robustness to feature noise (degradation curve, cached by time window)
    st.subheader("Model Robustness to Feature Noise")
    noise_pcts, auc_log, auc_mlp, auc_xgb = compute_degradation_curve(
        time_window,
        X_scaled,
        y_eval,
        X_raw,
        artifacts_scaled.numeric_indices,
        artifacts_raw.numeric_indices,
        models["Logistic Regression"],
        models["MLP (Neural Network)"],
        models["XGBoost"],
    )
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(noise_pcts, auc_log, label="Logistic Regression")
    ax.plot(noise_pcts, auc_mlp, label="MLP")
    ax.plot(noise_pcts, auc_xgb, label="XGBoost")
    ax.set_xlabel("Feature Noise (%)")
    ax.set_ylabel("ROC AUC")
    ax.set_title("Model Robustness to Feature Noise")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)

    with st.expander("Current configuration details"):
        st.write(
            {
                "time_window": time_window,
                "noise_level_pct": noise_pct,
                "default_shift_pct": default_shift_pct,
                "n_validation": int(len(val_df)),
                "n_future": int(len(future_df)),
            }
        )


if __name__ == "__main__":
    main()

