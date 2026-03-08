"""
ML Model Monitoring Dashboard: drift simulation and detection.
Run from project root: streamlit run dashboard/app.py

Architecture (3 layers — avoids recompute on every interaction):
┌─────────────────────────────────────────────────────────────────────────┐
│ 1. BASELINE (runs once) — @st.cache_data / @st.cache_resource           │
│    • load datasets, build features, train models                         │
│    • compute baseline predictions (no drift)                             │
│    • Never rerun unless app restarts or dataset changes                  │
├─────────────────────────────────────────────────────────────────────────┤
│ 2. SIMULATION (runs on demand only when "Run Simulation" clicked)       │
│    • apply drift to validation/future arrays (NumPy, no DataFrame copy)  │
│    • run inference (predict_proba on drifted X)                          │
│    • compute Brier/accuracy — total time <200ms                          │
├─────────────────────────────────────────────────────────────────────────┤
│ 3. UI (display only)                                                     │
│    • sliders do NOT trigger recompute                                    │
│    • only "Train Models" and "Run Simulation" buttons trigger work       │
└─────────────────────────────────────────────────────────────────────────┘
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import streamlit as st
import plotly.graph_objects as go
import matplotlib.pyplot as plt

# Project root
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

from src.config import (
    DATASET_GERMAN,
    DATASET_GIVE_ME_CREDIT,
    DATASET_HOME_CREDIT,
    DATASET_LENDING_CLUB,
    DEFAULT_ROLLING_WINDOW,
    RANDOM_SEED,
)
from src.data_loader import (
    SPLIT_FUTURE_OOS,
    SPLIT_TRAIN,
    SPLIT_VALIDATION_OOS,
    get_dataset_load_fn,
)
from src.drift_detection import (
    drift_alert,
    kl_divergence,
    population_stability_index,
    psi_per_feature,
    psi_status,
)
from sklearn.metrics import accuracy_score

from src.evaluation import (
    compute_calibration_from_predictions,
    plot_calibration_curves,
    rolling_brier_scores,
    safe_brier_score,
)
from src.models import train_models
from src.preprocessing import (
    build_numeric_categorical_preprocessor,
    fit_transform_splits,
    get_feature_columns,
    get_preprocessor_config,
)
from src.stress_simulation import DriftParams, simulate_drift

np.random.seed(RANDOM_SEED)

st.set_page_config(page_title="Model Reliability Lab", layout="wide")

# ---------------------------------------------------------------------------
# Session state keys: avoid recompute on every rerun
# ---------------------------------------------------------------------------
SESSION_DATA = "dashboard_data"
SESSION_MODELS = "dashboard_models"
SESSION_DATASET = "dashboard_dataset"
SESSION_BASELINE_PREDICTIONS = "dashboard_baseline_predictions"
SESSION_SIMULATION_RESULT = "dashboard_simulation_result"
SESSION_DRIFT_PARAMS = "dashboard_drift_params"


def _get_cached_data(dataset_name: str) -> dict | None:
    """Return cached preprocessed data for dataset if present and still current."""
    if st.session_state.get(SESSION_DATASET) != dataset_name:
        return None
    return st.session_state.get(SESSION_DATA)


def _get_cached_models(dataset_name: str) -> dict | None:
    """Return cached trained models for dataset if present and still current."""
    if st.session_state.get(SESSION_DATASET) != dataset_name:
        return None
    return st.session_state.get(SESSION_MODELS)


@st.cache_data(show_spinner=True, ttl=3600)
def load_and_preprocess(dataset_name: str) -> dict:
    """Load dataset, temporal split, fit preprocessor. Cached 1h."""
    logger.info("Loading and preprocessing dataset: %s", dataset_name)
    load_fn, target_col = get_dataset_load_fn(dataset_name)
    raw_path = ROOT / "data" / "raw"
    if dataset_name == DATASET_HOME_CREDIT:
        train_df, val_df, future_df, year_ranges = load_fn(raw_path, nrows=30_000)
    elif dataset_name == DATASET_LENDING_CLUB:
        train_df, val_df, future_df, year_ranges = load_fn(raw_path, nrows=150_000)
    else:
        train_df, val_df, future_df, year_ranges = load_fn(raw_path)
    num_cols, cat_cols = get_preprocessor_config(dataset_name)
    feature_cols = [c for c in (num_cols + cat_cols) if c in train_df.columns]
    for df in (train_df, val_df, future_df):
        df.dropna(subset=[target_col], inplace=True)
    preprocessor = build_numeric_categorical_preprocessor(num_cols, cat_cols, scale=True)
    X_train, y_train, X_val, y_val, X_future, y_future = fit_transform_splits(
        preprocessor, train_df, val_df, future_df, feature_cols, target_col
    )
    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_future": X_future,
        "y_future": y_future,
        "preprocessor": preprocessor,
        "target_col": target_col,
        "train_df": train_df,
        "val_df": val_df,
        "future_df": future_df,
        "year_ranges": year_ranges,
    }


@st.cache_resource(show_spinner=True)
def get_trained_models_cached(dataset_name: str):
    """Train and cache models. Runs once per session per dataset. Never retrains on slider move."""
    logger.info("Training models for dataset: %s", dataset_name)
    data = load_and_preprocess(dataset_name)
    return train_models(data["X_train"], data["y_train"])


def _prob_positive_class(clf, X: np.ndarray) -> np.ndarray:
    """Get P(positive class=1) from predict_proba. Handles class ordering."""
    proba = clf.predict_proba(X)
    classes = getattr(clf, "classes_", np.array([0, 1]))
    pos_idx = int(np.argmax(classes == 1)) if 1 in classes else 1
    return np.clip(proba[:, pos_idx].ravel(), 0.0, 1.0)


def compute_baseline_predictions(models: dict, X_val: np.ndarray, y_val: np.ndarray, X_future: np.ndarray, y_future: np.ndarray) -> dict:
    """
    Compute baseline predictions (no drift). NumPy arrays in, dict of arrays out.
    Uses predict_proba[:, pos_class] for P(default). Cached in session_state.
    """
    result: dict = {}
    for name, clf in models.items():
        p_val = _prob_positive_class(clf, X_val)
        p_future = _prob_positive_class(clf, X_future)
        result[name] = {
            "y_val": np.asarray(y_val).ravel(),
            "p_val": p_val,
            "y_future": np.asarray(y_future).ravel(),
            "p_future": p_future,
        }
    return result


# Alert sensitivity options
ALERT_SENSITIVITY_OPTIONS = {
    "Conservative (99th percentile)": 99,
    "Balanced (95th percentile)": 95,
    "Sensitive (90th percentile)": 90,
}


def render_controls(key_prefix: str) -> tuple[float, float, str, int, int]:
    """Render sidebar controls. Sliders do NOT trigger simulation; only 'Run Simulation' does."""
    st.sidebar.markdown("### Drift parameters")
    noise_pct = st.sidebar.slider(
        "Feature Noise (%)",
        min_value=0,
        max_value=30,
        value=5,
        step=5,
        help="Simulates data drift. Applied when you click Run Simulation.",
        key=f"{key_prefix}_noise",
    )
    downturn_severity_pct = st.sidebar.slider(
        "Economic Downturn Severity (%)",
        min_value=0,
        max_value=30,
        value=10,
        step=5,
        help="Label/concept drift severity. Applied when you click Run Simulation.",
        key=f"{key_prefix}_downturn_severity",
    )
    downturn_speed = st.sidebar.selectbox(
        "Economic Downturn Speed",
        options=["Gradual", "Moderate", "Sudden"],
        index=0,
        help="Concept drift speed.",
        key=f"{key_prefix}_downturn_speed",
    )
    rolling_window = st.sidebar.slider(
        "Monitoring Window Size",
        min_value=100,
        max_value=2000,
        value=DEFAULT_ROLLING_WINDOW,
        step=100,
        help="Rolling window for Brier chart.",
        key=f"{key_prefix}_rolling_window",
    )
    alert_option = st.sidebar.selectbox(
        "Alert Sensitivity",
        options=list(ALERT_SENSITIVITY_OPTIONS.keys()),
        index=1,
        key=f"{key_prefix}_alert_sensitivity",
    )
    alert_percentile = ALERT_SENSITIVITY_OPTIONS[alert_option]
    return (
        noise_pct / 100.0,
        downturn_severity_pct / 100.0,
        downturn_speed,
        rolling_window,
        alert_percentile,
    )


def run_simulation_and_store(
    dataset_name: str,
    data: dict,
    models: dict,
    params: DriftParams,
) -> dict:
    """Run drift simulation and return results. Pure compute; no UI."""
    return simulate_drift(
        models,
        data["X_val"],
        data["y_val"],
        data["X_future"],
        data["y_future"],
        params,
    )


def render_dataset_tab(dataset_name: str) -> None:
    """Load data and models once; run simulation only when 'Run Simulation' is clicked."""
    key_prefix = dataset_name.replace(" ", "_").lower()

    # 1) Ensure data is in session_state (load at most once per dataset)
    cached_data = _get_cached_data(dataset_name)
    if cached_data is None:
        try:
            logger.info("Loading dataset: %s", dataset_name)
            cached_data = load_and_preprocess(dataset_name)
            st.session_state[SESSION_DATA] = cached_data
            st.session_state[SESSION_DATASET] = dataset_name
            st.session_state[SESSION_MODELS] = None
            st.session_state[SESSION_BASELINE_PREDICTIONS] = None
            st.session_state[SESSION_SIMULATION_RESULT] = None
        except FileNotFoundError as e:
            st.warning("Dataset not found: %s", e)
            return
    data = cached_data

    # 2) Models: only after "Train Models" is clicked (no auto-train on slider move)
    cached_models = _get_cached_models(dataset_name)
    if cached_models is None:
        if st.sidebar.button("Train Models", key=f"{key_prefix}_train", type="primary"):
            logger.info("Training models for: %s", dataset_name)
            cached_models = get_trained_models_cached(dataset_name)
            st.session_state[SESSION_MODELS] = cached_models
            # Baseline predictions (no drift) — compute once, cache in session_state
            baseline = compute_baseline_predictions(
                cached_models,
                data["X_val"],
                data["y_val"],
                data["X_future"],
                data["y_future"],
            )
            st.session_state[SESSION_BASELINE_PREDICTIONS] = baseline
            st.session_state[SESSION_SIMULATION_RESULT] = None
            st.session_state[SESSION_DRIFT_PARAMS] = DriftParams(noise_level=0.0, downturn_severity=0.0, downturn_speed="Gradual", random_state=RANDOM_SEED)
            st.rerun()
        else:
            st.info("Click **Train Models** in the sidebar to train and run baseline evaluation.")
            return
    models = cached_models

    # 3) Controls (sliders do not trigger simulation)
    noise_level, downturn_severity, downturn_speed, window, alert_percentile = render_controls(
        key_prefix
    )

    # 4) Run Simulation button: only then run drift and update session_state
    if st.sidebar.button("Run Simulation", key=f"{key_prefix}_run_sim", type="primary"):
        params = DriftParams(
            noise_level=noise_level,
            downturn_severity=downturn_severity,
            downturn_speed=downturn_speed,
            random_state=RANDOM_SEED,
        )
        result = run_simulation_and_store(dataset_name, data, models, params)
        st.session_state[SESSION_SIMULATION_RESULT] = result
        st.session_state[SESSION_DRIFT_PARAMS] = params
        st.rerun()

    # 5) What to show: simulation result if user ran one, else baseline predictions
    simulation_result = st.session_state.get(SESSION_SIMULATION_RESULT)
    if simulation_result is None:
        simulation_result = st.session_state.get(SESSION_BASELINE_PREDICTIONS)
    if simulation_result is None:
        st.warning("No predictions yet. Click **Run Simulation** after training.")
        return

    # Determine if we're showing baseline (no drift) or simulation results
    is_baseline = st.session_state.get(SESSION_SIMULATION_RESULT) is None

    # 6) Year range display
    year_ranges = data.get("year_ranges", {})
    if year_ranges:
        st.markdown(
            f"**Training Period:** {year_ranges.get(SPLIT_TRAIN, '—')} · "
            f"**Validation (Out-of-Sample):** {year_ranges.get(SPLIT_VALIDATION_OOS, '—')} · "
            f"**Future Holdout (Out-of-Sample):** {year_ranges.get(SPLIT_FUTURE_OOS, '—')}"
        )
    st.divider()

    # 7) Baseline vs current metrics (Brier + accuracy)
    baseline_preds = st.session_state.get(SESSION_BASELINE_PREDICTIONS)
    metrics_val = {}
    metrics_future = {}
    baseline_future = {}
    for name, res in simulation_result.items():
        y_v = np.asarray(res["y_val"]).ravel()
        y_f = np.asarray(res["y_future"]).ravel()
        p_v = np.clip(np.asarray(res["p_val"]).ravel(), 0.0, 1.0)
        p_f = np.clip(np.asarray(res["p_future"]).ravel(), 0.0, 1.0)
        pred_v = (p_v >= 0.5).astype(np.int32)
        pred_f = (p_f >= 0.5).astype(np.int32)
        metrics_val[name] = {"brier": safe_brier_score(y_v, p_v), "accuracy": float(accuracy_score(y_v, pred_v))}
        metrics_future[name] = {"brier": safe_brier_score(y_f, p_f), "accuracy": float(accuracy_score(y_f, pred_f))}
        if baseline_preds and name in baseline_preds:
            y_bl = np.asarray(baseline_preds[name]["y_future"]).ravel()
            p_bl = np.clip(np.asarray(baseline_preds[name]["p_future"]).ravel(), 0.0, 1.0)
            pred_bl = (p_bl >= 0.5).astype(np.int32)
            baseline_future[name] = {"brier": safe_brier_score(y_bl, p_bl), "accuracy": float(accuracy_score(y_bl, pred_bl))}

    # Show baseline vs current metrics
    st.subheader("Model evaluation")
    if baseline_preds:
        bl_y_val = np.asarray(data["y_val"]).ravel()
        bl_metrics_val = {}
        for name in ["Logistic Regression", "MLP", "XGBoost"]:
            if name in baseline_preds:
                p = np.clip(np.asarray(baseline_preds[name]["p_val"]).ravel(), 0.0, 1.0)
                pred = (p >= 0.5).astype(np.int32)
                bl_metrics_val[name] = {"brier": safe_brier_score(bl_y_val, p), "accuracy": float(accuracy_score(bl_y_val, pred))}
        if bl_metrics_val:
            st.markdown("**Baseline (validation set, no drift)** — Brier / Accuracy")
            st.caption(" · ".join(f"{n}: {bl_metrics_val[n]['brier']:.3f} / {bl_metrics_val[n]['accuracy']:.3f}" for n in bl_metrics_val))
    st.markdown("**Current (future holdout)**" + (" — no drift" if is_baseline else " — with drift applied"))

    # Alert logic: compare current Brier to baseline; alert on degradation
    if baseline_future:
        # Use baseline Brier as reference; alert if current is much worse
        baseline_briers = [baseline_future[n]["brier"] for n in ["Logistic Regression", "MLP", "XGBoost"] if n in baseline_future]
        base_brier = float(np.mean(baseline_briers)) if baseline_briers else 0.2
        inv_thresh = base_brier * 1.15
        retrain_thresh = base_brier * 1.30
    else:
        brier_vals = [metrics_val[n]["brier"] for n in simulation_result]
        inv_thresh = max(float(np.percentile(brier_vals, alert_percentile)), 0.15)
        retrain_thresh = max(inv_thresh + 0.05, 0.25)

    c1, c2, c3 = st.columns(3)
    for col, name in [(c1, "Logistic Regression"), (c2, "MLP"), (c3, "XGBoost")]:
        with col:
            m = metrics_future.get(name, {})
            b = m.get("brier", float("nan"))
            acc = m.get("accuracy", float("nan"))
            status = drift_alert(b, inv_thresh, retrain_thresh)
            if status == "Stable":
                st.success("✔ Stable")
            elif status == "Investigate Drift":
                st.warning("⚠ Investigate Drift")
            else:
                st.error("⛔ Retrain Recommended")
            delta = ""
            if name in baseline_future:
                d_b = b - baseline_future[name]["brier"]
                d_a = acc - baseline_future[name]["accuracy"]
                delta = f" (ΔBrier {d_b:+.3f}, ΔAcc {d_a:+.3f})"
            st.caption(f"{name} — Brier: {b:.4f}, Accuracy: {acc:.4f}{delta}")

    # 8) Calibration curve (reuses existing predictions)
    st.subheader("Model Calibration")
    y_future_arr = np.asarray(data["y_future"]).ravel()
    predictions_for_cal = {n: simulation_result[n]["p_future"] for n in ["Logistic Regression", "MLP", "XGBoost"] if n in simulation_result}
    if predictions_for_cal:
        cal_data = compute_calibration_from_predictions(y_future_arr, predictions_for_cal, n_bins=10)
        if cal_data:
            cal_fig = plot_calibration_curves(cal_data)
            st.pyplot(cal_fig)
            plt.close(cal_fig)

    # 9) Rolling Brier chart (future period)
    y_future = data["y_future"]
    n = len(y_future)
    win = min(max(1, window), n - 1) if n > 1 else 1
    x_axis = np.arange(n - win + 1)
    fig = go.Figure()
    for name in ["Logistic Regression", "MLP", "XGBoost"]:
        if name in simulation_result:
            p_f = simulation_result[name]["p_future"]
            briers = rolling_brier_scores(y_future, p_f, win)
            fig.add_trace(go.Scatter(x=x_axis, y=briers, name=name, mode="lines"))
    fig.update_layout(
        title="Brier Score Over Time (Future Holdout)",
        xaxis_title="Time (window index)",
        yaxis_title="Brier Score",
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        height=400,
    )
    st.plotly_chart(fig, use_container_width=True)

    # 10) Drift diagnostics: top drifting features (PSI)
    st.subheader("Drift diagnostics")
    train_df = data["train_df"]
    future_df = data["future_df"]
    target_col = data["target_col"]
    num_cols, cat_cols = get_preprocessor_config(dataset_name)
    feature_cols = [c for c in (num_cols + cat_cols) if c in train_df.columns and c in future_df.columns]
    top_psi = psi_per_feature(train_df, future_df, feature_cols, top_n=8)
    if top_psi:
        st.markdown("**Top drifting features (PSI)**")
        for col, psi in top_psi:
            st.caption(f"{col} — PSI: {psi:.4f} ({psi_status(psi)})")
    if num_cols and num_cols[0] in train_df.columns and num_cols[0] in future_df.columns:
        t_vals = train_df[num_cols[0]].dropna().values
        f_vals = future_df[num_cols[0]].dropna().values
        kl = kl_divergence(t_vals, f_vals)
        st.markdown(f"**KL Divergence** (train vs future, first feature): {kl:.4f}")
    base_train = train_df[target_col].mean()
    base_future = future_df[target_col].mean()
    st.markdown(f"**Default rate (train):** {base_train:.4f} | **Default rate (future):** {base_future:.4f}")


DATASET_OPTIONS = [
    DATASET_GIVE_ME_CREDIT,
    DATASET_HOME_CREDIT,
    DATASET_GERMAN,
    DATASET_LENDING_CLUB,
]


def main() -> None:
    if st.sidebar.button("Reload app", key="reload_app", help="Use if the page is blank after a browser refresh"):
        st.rerun()
    st.sidebar.caption("If the page is blank after a hard refresh (Ctrl+Shift+R), use normal refresh (F5) or click Reload app above.")
    st.sidebar.markdown("### Dataset")
    selected = st.sidebar.selectbox(
        "Select dataset",
        options=DATASET_OPTIONS + ["Results"],
        key="dataset_selector",
        help="Only the selected dataset is loaded and trained; cache is reused.",
    )
    st.sidebar.caption("Data and models are cached. Adjust sliders then click **Run Simulation** to update metrics (no full recompute).")

    st.title("Model Reliability Lab")
    st.markdown("Evaluating Machine Learning Models Under Distribution Shift")
    st.markdown(
        "**Lifecycle:** Training Period → Validation (Out-of-Sample) → Future Holdout (Out-of-Sample) → Production Monitoring"
    )

    if selected == "Results":
        st.subheader("Aggregate Results")
        st.markdown("Model stability ranking and cross-dataset comparison can be extended here.")
        st.info("Use the dataset selector and **Run Simulation** to compare Logistic Regression, MLP, and XGBoost under stress.")
    else:
        render_dataset_tab(selected)


if __name__ == "__main__":
    main()
