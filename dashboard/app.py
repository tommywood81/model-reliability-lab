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
    SCENARIOS,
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
SESSION_CUTOFF = "dashboard_train_cutoff"
SESSION_BASELINE_PREDICTIONS = "dashboard_baseline_predictions"
SESSION_SIMULATION_RESULT = "dashboard_simulation_result"
SESSION_DRIFT_PARAMS = "dashboard_drift_params"


def _get_cached_data(dataset_name: str, train_cutoff_year: int | None = None) -> dict | None:
    """Return cached preprocessed data for dataset/cutoff if present and still current."""
    if st.session_state.get(SESSION_DATASET) != dataset_name:
        return None
    if st.session_state.get(SESSION_CUTOFF) != train_cutoff_year:
        return None
    return st.session_state.get(SESSION_DATA)


def _get_cached_models(dataset_name: str, train_cutoff_year: int | None = None) -> dict | None:
    """Return cached trained models for dataset/cutoff if present and still current."""
    if st.session_state.get(SESSION_DATASET) != dataset_name:
        return None
    if st.session_state.get(SESSION_CUTOFF) != train_cutoff_year:
        return None
    return st.session_state.get(SESSION_MODELS)


@st.cache_data(show_spinner=True, ttl=3600)
def load_and_preprocess(dataset_name: str, train_cutoff_year: int | None = None) -> dict:
    """Load dataset, temporal split, fit preprocessor. Cached 1h. train_cutoff_year used for Lending Club."""
    logger.info("Loading and preprocessing dataset: %s cutoff=%s", dataset_name, train_cutoff_year)
    load_fn, target_col = get_dataset_load_fn(dataset_name)
    raw_path = ROOT / "data" / "raw"
    kwargs: dict = {}
    if dataset_name == DATASET_HOME_CREDIT:
        kwargs = {"nrows": 30_000}
    elif dataset_name == DATASET_LENDING_CLUB:
        kwargs = {"nrows": 150_000, "train_cutoff_year": train_cutoff_year}
    result = load_fn(raw_path, **kwargs)
    (
        train_df, val_df, future_df, year_ranges,
        train_years, val_years, future_years,
        train_months, val_months, future_months,
    ) = result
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
        "train_years": train_years,
        "val_years": val_years,
        "future_years": future_years,
        "train_months": train_months,
        "val_months": val_months,
        "future_months": future_months,
    }


@st.cache_resource(show_spinner=True)
def get_trained_models_cached(dataset_name: str, train_cutoff_year: int | None = None):
    """Train and cache models. Runs once per session per dataset/cutoff. Never retrains on slider move."""
    logger.info("Training models for dataset: %s cutoff=%s", dataset_name, train_cutoff_year)
    data = load_and_preprocess(dataset_name, train_cutoff_year)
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

MONTH_NAMES = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

DOWNTURN_PCT_OPTIONS = [0, 2, 4, 6, 8]  # 0–8% discrete


def render_controls(
    key_prefix: str,
    dataset_name: str,
    year_ranges: dict,
) -> tuple[float, float, str, int, int, int, int]:
    """
    Render sidebar controls. Returns (noise, downturn, speed, rolling_window, alert_pct,
    drift_start_year, drift_start_month). Training cutoff is set separately for Lending Club.
    """
    st.sidebar.markdown("### Scenario")
    scenario_labels = [s[0] for s in SCENARIOS]
    scenario_idx = st.sidebar.selectbox(
        "Preset scenario",
        options=range(len(SCENARIOS)),
        format_func=lambda i: scenario_labels[i],
        index=0,
        key=f"{key_prefix}_scenario",
    )
    name, noise_pct, downturn_pct, speed = SCENARIOS[scenario_idx]
    st.sidebar.caption(name)

    st.sidebar.markdown("### Drift parameters")
    default_noise = min(20, int(round(noise_pct * 100)))
    noise_level = st.sidebar.slider(
        "Feature Noise (%)",
        min_value=0,
        max_value=20,
        value=default_noise,
        step=2,
        help="Covariate drift: 0–20%. Applied when you click Run Simulation.",
        key=f"{key_prefix}_noise",
    ) / 100.0
    default_downturn = min(8, int(round(downturn_pct * 100)))
    downturn_idx = DOWNTURN_PCT_OPTIONS.index(default_downturn) if default_downturn in DOWNTURN_PCT_OPTIONS else 0
    downturn_severity_pct = st.sidebar.selectbox(
        "Economic Downturn Severity (%)",
        options=DOWNTURN_PCT_OPTIONS,
        index=downturn_idx,
        format_func=lambda x: f"{x}%",
        help="Label/concept drift. Above 8% is unrealistic.",
        key=f"{key_prefix}_downturn_severity",
    )
    downturn_severity = downturn_severity_pct / 100.0
    downturn_speed = st.sidebar.selectbox(
        "Downturn speed",
        options=["Gradual", "Sudden", "Shock"],
        index=["Gradual", "Sudden", "Shock"].index(speed),
        help="Gradual = drift accumulates over time. Sudden = step change. Shock = abrupt spike then recovery.",
        key=f"{key_prefix}_downturn_speed",
    )
    rolling_window = st.sidebar.slider(
        "Monitoring Window Size",
        min_value=100,
        max_value=2000,
        value=DEFAULT_ROLLING_WINDOW,
        step=100,
        help="Rolling window for Brier and PSI-over-time charts.",
        key=f"{key_prefix}_rolling_window",
    )
    alert_option = st.sidebar.selectbox(
        "Alert Sensitivity",
        options=list(ALERT_SENSITIVITY_OPTIONS.keys()),
        index=1,
        key=f"{key_prefix}_alert_sensitivity",
    )
    alert_percentile = ALERT_SENSITIVITY_OPTIONS[alert_option]

    # Drift start date
    try:
        future_range = year_ranges.get(SPLIT_FUTURE_OOS, "")
        if "–" in future_range:
            parts = future_range.split("–")
            y1, y2 = int(parts[0].strip()), int(parts[1].strip())
        else:
            y1, y2 = 2017, 2018
    except Exception:
        y1, y2 = 2017, 2018
    drift_start_year_out = st.sidebar.number_input(
        "Drift start year",
        min_value=y1,
        max_value=y2 + 1,
        value=y1,
        step=1,
        key=f"{key_prefix}_drift_year",
    )
    drift_start_month_out = st.sidebar.selectbox(
        "Drift start month",
        options=range(12),
        format_func=lambda i: MONTH_NAMES[i],
        index=5,  # June
        key=f"{key_prefix}_drift_month",
    )

    return (
        noise_level,
        downturn_severity,
        downturn_speed,
        rolling_window,
        alert_percentile,
        drift_start_year_out,
        drift_start_month_out,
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
        future_years=data.get("future_years"),
        future_months=data.get("future_months"),
    )


def render_dataset_tab(dataset_name: str) -> None:
    """Load data and models once; run simulation only when 'Run Simulation' is clicked."""
    key_prefix = dataset_name.replace(" ", "_").lower()

    # Training cutoff year (Lending Club only) — must be set before load
    train_cutoff_year: int | None = None
    if dataset_name == DATASET_LENDING_CLUB:
        train_cutoff_year = st.sidebar.number_input(
            "Training cutoff year",
            min_value=2008,
            max_value=2016,
            value=2014,
            step=1,
            help="Validation = cutoff+1 to cutoff+2, Future = cutoff+3 to cutoff+4.",
            key=f"{key_prefix}_cutoff_year",
        )

    # 1) Ensure data is in session_state (load at most once per dataset/cutoff)
    cached_data = _get_cached_data(dataset_name, train_cutoff_year)
    if cached_data is None:
        try:
            logger.info("Loading dataset: %s cutoff=%s", dataset_name, train_cutoff_year)
            cached_data = load_and_preprocess(dataset_name, train_cutoff_year)
            st.session_state[SESSION_DATA] = cached_data
            st.session_state[SESSION_DATASET] = dataset_name
            st.session_state[SESSION_CUTOFF] = train_cutoff_year
            st.session_state[SESSION_MODELS] = None
            st.session_state[SESSION_BASELINE_PREDICTIONS] = None
            st.session_state[SESSION_SIMULATION_RESULT] = None
        except FileNotFoundError as e:
            st.warning("Dataset not found: %s", e)
            return
    data = cached_data

    # 2) Models: only after "Train Models" is clicked (no auto-train on slider move)
    cached_models = _get_cached_models(dataset_name, train_cutoff_year)
    if cached_models is None:
        if st.sidebar.button("Train Models", key=f"{key_prefix}_train", type="primary"):
            logger.info("Training models for: %s", dataset_name)
            cached_models = get_trained_models_cached(dataset_name, train_cutoff_year)
            st.session_state[SESSION_MODELS] = cached_models
            baseline = compute_baseline_predictions(
                cached_models,
                data["X_val"],
                data["y_val"],
                data["X_future"],
                data["y_future"],
            )
            st.session_state[SESSION_BASELINE_PREDICTIONS] = baseline
            st.session_state[SESSION_SIMULATION_RESULT] = None
            st.session_state[SESSION_DRIFT_PARAMS] = DriftParams(
                noise_level=0.0, downturn_severity=0.0, downturn_speed="Gradual",
                random_state=RANDOM_SEED, drift_start_year=None, drift_start_month=None,
            )
            st.rerun()
        else:
            st.info("Click **Train Models** in the sidebar to train and run baseline evaluation.")
            return
    models = cached_models

    # 3) Controls (sliders do not trigger simulation)
    (
        noise_level, downturn_severity, downturn_speed, window, alert_percentile,
        drift_start_year, drift_start_month,
    ) = render_controls(key_prefix, dataset_name, data["year_ranges"])

    # 4) Run Simulation button: only then run drift and update session_state
    if st.sidebar.button("Run Simulation", key=f"{key_prefix}_run_sim", type="primary"):
        params = DriftParams(
            noise_level=noise_level,
            downturn_severity=downturn_severity,
            downturn_speed=downturn_speed,
            random_state=RANDOM_SEED,
            drift_start_year=drift_start_year,
            drift_start_month=drift_start_month,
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

    # 6) Model Lifecycle Timeline
    year_ranges = data.get("year_ranges", {})
    train_range = year_ranges.get(SPLIT_TRAIN, "—")
    val_range = year_ranges.get(SPLIT_VALIDATION_OOS, "—")
    future_range = year_ranges.get(SPLIT_FUTURE_OOS, "—")
    try:
        if "–" in train_range and "–" in val_range and "–" in future_range:
            t1, t2 = [int(x.strip()) for x in train_range.split("–")]
            v1, v2 = [int(x.strip()) for x in val_range.split("–")]
            f1, f2 = [int(x.strip()) for x in future_range.split("–")]
            prod_end = f2 + 4
            y_min, y_max = t1, prod_end
            fig_timeline = go.Figure()
            fig_timeline.add_shape(type="rect", x0=t1, x1=t2+0.5, y0=0, y1=1, line=dict(width=0), fillcolor="rgba(31,119,180,0.4)")
            fig_timeline.add_shape(type="rect", x0=v1, x1=v2+0.5, y0=0, y1=1, line=dict(width=0), fillcolor="rgba(255,127,14,0.4)")
            fig_timeline.add_shape(type="rect", x0=f1, x1=f2+0.5, y0=0, y1=1, line=dict(width=0), fillcolor="rgba(44,160,44,0.4)")
            fig_timeline.add_shape(type="rect", x0=f2+0.5, x1=prod_end, y0=0, y1=1, line=dict(width=0), fillcolor="rgba(128,128,128,0.3)")
            fig_timeline.update_layout(xaxis=dict(range=[y_min, y_max], title="Year"), yaxis=dict(showticklabels=False, range=[-0.1, 1.1]), height=120, margin=dict(t=10,b=30), showlegend=False)
            fig_timeline.add_annotation(x=(t1+t2)/2, y=0.5, text="Training", showarrow=False, font=dict(size=11))
            fig_timeline.add_annotation(x=(v1+v2)/2, y=0.5, text="Validation (OOS)", showarrow=False, font=dict(size=11))
            fig_timeline.add_annotation(x=(f1+f2)/2, y=0.5, text="Future Holdout (OOS)", showarrow=False, font=dict(size=11))
            fig_timeline.add_annotation(x=(f2+0.5+prod_end)/2, y=0.5, text="Production Monitoring", showarrow=False, font=dict(size=11))
            st.plotly_chart(fig_timeline, use_container_width=True)
    except Exception:
        pass
    st.markdown(
        f"**Training Period:** {train_range} · **Validation (OOS):** {val_range} · "
        f"**Future Holdout (OOS):** {future_range}"
    )
    st.caption("Training cutoff year drives validation (cutoff+1 to cutoff+2) and future (cutoff+3 to cutoff+4).")
    st.divider()

    # 6b) Drift Types Demonstration
    st.subheader("Drift Types Demonstration")
    future_years_demo = data.get("future_years")
    train_df_demo = data["train_df"]
    future_df_demo = data["future_df"]
    with st.expander("Covariate Drift — Feature distribution before and after"):
        num_cols_d, cat_cols_d = get_preprocessor_config(dataset_name)
        feat_first = next((c for c in (num_cols_d + cat_cols_d) if c in train_df_demo.columns and c in future_df_demo.columns), None)
        if feat_first:
            fig_hist = go.Figure()
            fig_hist.add_trace(go.Histogram(x=train_df_demo[feat_first].dropna(), name="Train", opacity=0.6, nbinsx=30))
            fig_hist.add_trace(go.Histogram(x=future_df_demo[feat_first].dropna(), name="Future", opacity=0.6, nbinsx=30))
            fig_hist.update_layout(barmode="overlay", title=f"Feature: {feat_first}", xaxis_title=feat_first, height=300)
            st.plotly_chart(fig_hist, use_container_width=True)
        st.caption("Covariate drift: input feature distributions change between train and future (e.g. income, FICO).")
    with st.expander("Concept Drift — Calibration before and after"):
        st.caption("Concept drift: relationship between features and target changes; calibration worsens (see Calibration section above).")
    with st.expander("Label Drift — Default rate over time"):
        if future_years_demo is not None and len(future_years_demo) == len(np.asarray(data["y_future"]).ravel()):
            y_f = np.asarray(data["y_future"]).ravel()
            uniq_y = sorted(np.unique(future_years_demo))
            rates = [float(np.mean(y_f[future_years_demo == y])) for y in uniq_y]
            fig_label = go.Figure()
            fig_label.add_trace(go.Scatter(x=uniq_y, y=rates, mode="lines+markers", name="Default rate"))
            fig_label.update_layout(title="Default Rate vs Year", xaxis_title="Year", yaxis_title="Default rate", height=300)
            st.plotly_chart(fig_label, use_container_width=True)
        st.caption("Label drift: target distribution shifts over time (e.g. higher default rate in crisis).")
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

    # 8) Model Stability Ranking
    st.subheader("Model Stability Under Drift")
    if baseline_future and metrics_future:
        deltas = []
        for name in ["Logistic Regression", "MLP", "XGBoost"]:
            if name not in baseline_future or name not in metrics_future:
                continue
            b_base = baseline_future[name]["brier"]
            b_curr = metrics_future[name]["brier"]
            deltas.append((name, b_curr - b_base, b_curr, b_base))
        if deltas:
            deltas.sort(key=lambda x: x[1])  # smallest Brier increase = most robust
            best = deltas[0][0]
            st.success(f"**Most robust model under drift:** {best}")
            st.caption("Ranked by smallest Brier increase from baseline (validation) to current (future with drift). "
                       "Lower Brier degradation indicates better calibration and accuracy stability.")
            for name, delta_b, b_curr, b_base in deltas:
                st.write(f"- **{name}**: ΔBrier = {delta_b:+.4f} (baseline {b_base:.4f} → current {b_curr:.4f})")

    # 9) Calibration: baseline (validation) + future (with drift), diagonal, explanation
    st.subheader("Probability Calibration Under Distribution Shift")
    y_future_arr = np.asarray(data["y_future"]).ravel()
    y_val_arr = np.asarray(data["y_val"]).ravel()
    baseline_preds_cal = st.session_state.get(SESSION_BASELINE_PREDICTIONS)
    predictions_future = {n: simulation_result[n]["p_future"] for n in ["Logistic Regression", "MLP", "XGBoost"] if n in simulation_result}
    if predictions_future:
        cal_data_future = compute_calibration_from_predictions(y_future_arr, predictions_future, n_bins=10)
        cal_data_val = None
        if baseline_preds_cal:
            preds_val = {n: baseline_preds_cal[n]["p_val"] for n in predictions_future if n in baseline_preds_cal}
            if preds_val:
                cal_data_val = compute_calibration_from_predictions(y_val_arr, preds_val, n_bins=10)
        if cal_data_future:
            fig_cal, ax_cal = plt.subplots(figsize=(7, 5))
            colors = {"Logistic Regression": "#1f77b4", "MLP": "#ff7f0e", "XGBoost": "#2ca02c"}
            ax_cal.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect calibration")
            for name in cal_data_future:
                if cal_data_val and name in cal_data_val:
                    d = cal_data_val[name]
                    ax_cal.plot(d["prob_pred"], d["prob_true"], "o--", color=colors.get(name, "gray"), alpha=0.7, label=f"{name} (validation)")
                d = cal_data_future[name]
                ax_cal.plot(d["prob_pred"], d["prob_true"], "s-", color=colors.get(name, "gray"), label=f"{name} (future)")
            ax_cal.set_xlabel("Predicted Probability")
            ax_cal.set_ylabel("Observed Frequency")
            ax_cal.set_title("Probability Calibration Under Distribution Shift")
            ax_cal.legend(loc="lower right", fontsize=8)
            ax_cal.set_xlim(0, 1)
            ax_cal.set_ylim(0, 1)
            ax_cal.grid(True, alpha=0.3)
            fig_cal.tight_layout()
            st.pyplot(fig_cal)
            plt.close(fig_cal)
        st.caption("Worsening calibration (curves deviating from the diagonal) increases Brier Score and indicates concept drift.")

    # 9) Model Performance Over Time (Brier vs Year) with Drift begins marker
    y_future = np.asarray(data["y_future"]).ravel()
    future_years_arr = data.get("future_years")
    n = len(y_future)
    win = min(max(1, window), n - 1) if n > 1 else 1
    n_windows = n - win + 1
    if future_years_arr is not None and len(future_years_arr) == n:
        x_years = np.array([np.mean(future_years_arr[i : i + win]) for i in range(n_windows)])
    else:
        x_years = np.arange(n_windows)
    fig = go.Figure()
    for name in ["Logistic Regression", "MLP", "XGBoost"]:
        if name in simulation_result:
            p_f = simulation_result[name]["p_future"]
            briers = rolling_brier_scores(y_future, p_f, win)
            fig.add_trace(go.Scatter(x=x_years, y=briers, name=name, mode="lines"))
    drift_params = st.session_state.get(SESSION_DRIFT_PARAMS)
    if drift_params and getattr(drift_params, "drift_start_year", None) is not None and len(x_years) > 0:
        drift_x = float(drift_params.drift_start_year)
        if getattr(drift_params, "drift_start_month", None) is not None:
            drift_x += (float(drift_params.drift_start_month) + 1) / 12.0
        fig.add_vline(x=drift_x, line_dash="dash", line_color="red", annotation_text="Drift begins")
    fig.update_layout(
        title="Model Performance Over Time (Brier Score vs Year)",
        xaxis_title="Year",
        yaxis_title="Brier Score",
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        height=400,
    )
    st.plotly_chart(fig, use_container_width=True)

    # 10) Drift Detection Timeline (PSI vs Year)
    future_years_psi = data.get("future_years")
    train_df = data["train_df"]
    future_df = data["future_df"]
    num_cols, cat_cols = get_preprocessor_config(dataset_name)
    feature_cols = [c for c in (num_cols + cat_cols) if c in train_df.columns and c in future_df.columns]
    if future_years_psi is not None and len(future_years_psi) == len(future_df) and feature_cols:
        unique_years = sorted(np.unique(future_years_psi))
        psi_over_time = []
        for yr in unique_years:
            idx = np.where(future_years_psi == yr)[0]
            if len(idx) < 10:
                continue
            slice_df = future_df.iloc[idx]
            top_psi_yr = psi_per_feature(train_df, slice_df, feature_cols, top_n=len(feature_cols))
            max_psi = max((p for _, p in top_psi_yr), default=0.0)
            psi_over_time.append((yr, max_psi))
        if psi_over_time:
            years_psi = [x[0] for x in psi_over_time]
            vals_psi = [x[1] for x in psi_over_time]
            fig_psi = go.Figure()
            fig_psi.add_trace(go.Scatter(x=years_psi, y=vals_psi, name="Max PSI (across features)", mode="lines+markers"))
            fig_psi.add_hline(y=0.1, line_dash="dot", line_color="orange", annotation_text="Moderate (0.1)")
            fig_psi.add_hline(y=0.2, line_dash="dot", line_color="red", annotation_text="Serious (0.2)")
            if drift_params and getattr(drift_params, "drift_start_year", None) is not None:
                fig_psi.add_vline(x=float(drift_params.drift_start_year), line_dash="dash", line_color="gray", annotation_text="Drift begins")
            fig_psi.update_layout(title="Drift Detection Metrics Over Time (PSI vs Year)", xaxis_title="Year", yaxis_title="PSI", height=350)
            st.plotly_chart(fig_psi, use_container_width=True)

    # 11) Top 10 drifting features with Status
    st.subheader("Drift diagnostics")
    target_col = data["target_col"]
    top_psi = psi_per_feature(train_df, future_df, feature_cols, top_n=10)
    if top_psi:
        st.markdown("**Top 10 drifting features (PSI)**")
        rows = [(col, f"{psi:.4f}", psi_status(psi)) for col, psi in top_psi]
        st.dataframe(
            [{"Feature": r[0], "PSI": r[1], "Status": r[2]} for r in rows],
            use_container_width=True,
            hide_index=True,
        )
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
    st.markdown(
        "Model Reliability Lab is an interactive dashboard that simulates how machine learning models behave under "
        "**distribution shift** and **economic stress**. It demonstrates how **covariate drift**, **concept drift**, "
        "and **label drift** affect predictive performance in production systems."
    )
    with st.expander("What is Distribution Shift?"):
        st.markdown(
            "**Distribution shift** occurs when the data a model sees in production differs from the data it was "
            "trained on. This can be due to changes in the population (who applies for credit), in the economy "
            "(recession, rates), or in data collection. Models that performed well at training time may degrade "
            "when the input or target distribution changes."
        )
    with st.expander("What is Population Stability Index (PSI)?"):
        st.markdown(
            "**PSI** measures how much a variable's distribution has shifted between two samples (e.g. train vs future). "
            "PSI < 0.1 is typically considered stable; 0.1–0.2 indicates moderate drift; > 0.2 indicates serious "
            "drift. It is commonly used in credit risk monitoring to flag features whose distribution has changed."
        )
    with st.expander("Why monitor Brier Score?"):
        st.markdown(
            "**Brier Score** measures the accuracy of probabilistic predictions (mean squared error between "
            "predicted probability and outcome). It rewards both **calibration** (probabilities match observed "
            "frequencies) and **discrimination**. When distribution shifts, calibration often worsens first, "
            "so rising Brier Score is an early signal to investigate or retrain."
        )

    if selected == "Results":
        st.subheader("Aggregate Results")
        st.markdown("Model stability ranking and cross-dataset comparison can be extended here.")
        st.info("Use the dataset selector and **Run Simulation** to compare Logistic Regression, MLP, and XGBoost under stress.")
    else:
        render_dataset_tab(selected)


if __name__ == "__main__":
    main()
