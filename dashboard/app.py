"""
Model Monitoring Dashboard: drift detection and retraining alerts.
One year of out-of-sample monitoring (12 months). Clean production-style console.
Run from project root: streamlit run dashboard/app.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import streamlit as st
import plotly.graph_objects as go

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
    RANDOM_SEED,
)
from src.data_loader import (
    SPLIT_FUTURE_OOS,
    SPLIT_TRAIN,
    SPLIT_VALIDATION_OOS,
    get_dataset_load_fn,
    get_dataset_year_range,
)
from src.drift_detection import psi_per_feature
from src.evaluation import safe_brier_score
from src.models import MODEL_NAMES, train_models
from src.preprocessing import (
    build_numeric_categorical_preprocessor,
    fit_transform_splits,
    get_preprocessor_config,
)
from src.stress_simulation import DriftParams, simulate_drift

np.random.seed(RANDOM_SEED)

st.set_page_config(page_title="Model Monitoring", layout="wide")

# Session state keys
SESSION_DATA = "dashboard_data"
SESSION_MODELS = "dashboard_models"
SESSION_DATASET = "dashboard_dataset"
SESSION_CUTOFF = "dashboard_train_cutoff"
SESSION_BASELINE_PREDICTIONS = "dashboard_baseline_predictions"
SESSION_DRIFT_PARAMS = "dashboard_drift_params"
SESSION_SELECTED_MODEL = "dashboard_selected_model"
SESSION_SIMULATION_RESULT = "dashboard_simulation_result"
SESSION_SIMULATION_CACHE = "dashboard_simulation_cache"  # model_name -> result dict


def _get_cached_data(dataset_name: str, train_cutoff_year: int | None = None) -> dict | None:
    if st.session_state.get(SESSION_DATASET) != dataset_name:
        return None
    if st.session_state.get(SESSION_CUTOFF) != train_cutoff_year:
        return None
    return st.session_state.get(SESSION_DATA)


def _get_cached_models(dataset_name: str, train_cutoff_year: int | None = None) -> dict | None:
    if st.session_state.get(SESSION_DATASET) != dataset_name:
        return None
    if st.session_state.get(SESSION_CUTOFF) != train_cutoff_year:
        return None
    return st.session_state.get(SESSION_MODELS)


@st.cache_data(show_spinner=True, ttl=3600)
def load_and_preprocess(dataset_name: str, train_cutoff_year: int | None = None) -> dict:
    logger.info("Loading dataset: %s cutoff=%s", dataset_name, train_cutoff_year)
    load_fn, target_col = get_dataset_load_fn(dataset_name)
    raw_path = ROOT / "data" / "raw"
    kwargs: dict = {"train_cutoff_year": train_cutoff_year}
    if dataset_name == DATASET_HOME_CREDIT:
        kwargs["nrows"] = 30_000
    elif dataset_name == DATASET_LENDING_CLUB:
        kwargs["nrows"] = 150_000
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
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_future": X_future, "y_future": y_future,
        "preprocessor": preprocessor, "target_col": target_col,
        "train_df": train_df, "val_df": val_df, "future_df": future_df,
        "year_ranges": year_ranges,
        "train_years": train_years, "val_years": val_years, "future_years": future_years,
        "train_months": train_months, "val_months": val_months, "future_months": future_months,
    }


@st.cache_resource(show_spinner=True)
def get_trained_models_cached(dataset_name: str, train_cutoff_year: int | None = None):
    logger.info("Training models for dataset: %s cutoff=%s", dataset_name, train_cutoff_year)
    data = load_and_preprocess(dataset_name, train_cutoff_year)
    return train_models(data["X_train"], data["y_train"])


def _prob_positive_class(clf, X: np.ndarray) -> np.ndarray:
    proba = clf.predict_proba(X)
    classes = getattr(clf, "classes_", np.array([0, 1]))
    pos_idx = int(np.argmax(classes == 1)) if 1 in classes else 1
    return np.clip(proba[:, pos_idx].ravel(), 0.0, 1.0)


def compute_baseline_predictions(models: dict, X_val: np.ndarray, y_val: np.ndarray, X_future: np.ndarray, y_future: np.ndarray) -> dict:
    result: dict = {}
    for name, clf in models.items():
        result[name] = {
            "y_val": np.asarray(y_val).ravel(),
            "p_val": _prob_positive_class(clf, X_val),
            "y_future": np.asarray(y_future).ravel(),
            "p_future": _prob_positive_class(clf, X_future),
        }
    return result


MODEL_CACHE_DIR = ROOT / "experiments" / "model_cache"


def _model_cache_key(dataset_name: str, train_cutoff_year: int | None) -> str:
    return f"{dataset_name}_cutoff_{train_cutoff_year or 'none'}"


def _load_models_and_baseline_from_disk(dataset_name: str, train_cutoff_year: int | None) -> tuple[dict | None, dict | None]:
    key = _model_cache_key(dataset_name, train_cutoff_year)
    models_path = MODEL_CACHE_DIR / f"models_{key}.pkl"
    baseline_path = MODEL_CACHE_DIR / f"baseline_{key}.pkl"
    if not (models_path.exists() and baseline_path.exists()):
        return None, None
    try:
        models = joblib.load(models_path)
        baseline = joblib.load(baseline_path)
        logger.info("Loaded cached models and baseline from disk: %s", key)
        return models, baseline
    except Exception as exc:
        logger.warning("Failed to load cached models/baseline for %s: %s", key, exc)
        return None, None


def _save_models_and_baseline_to_disk(dataset_name: str, train_cutoff_year: int | None, models: dict, baseline: dict) -> None:
    try:
        MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        key = _model_cache_key(dataset_name, train_cutoff_year)
        joblib.dump(models, MODEL_CACHE_DIR / f"models_{key}.pkl")
        joblib.dump(baseline, MODEL_CACHE_DIR / f"baseline_{key}.pkl")
        logger.info("Saved models and baseline to disk: %s", key)
    except Exception as exc:
        logger.warning("Failed to save to disk: %s", exc)


# Monitoring scenarios: (label, noise, downturn, extra_noise_for_custom)
MONITORING_SCENARIOS = [
    ("Stable Economy", 0.0, 0.0, 0.0),
    ("Credit Tightening", 0.02, 0.03, 0.02),
    ("Recession", 0.06, 0.06, 0.04),
    ("Severe Shock", 0.12, 0.10, 0.06),
    ("Custom", None, None, None),
]
MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _parse_year_range_from_data(data: dict) -> tuple[int, int]:
    year_ranges = data.get("year_ranges", {})
    train_r = year_ranges.get(SPLIT_TRAIN, "")
    future_r = year_ranges.get(SPLIT_FUTURE_OOS, "")
    try:
        min_year = int(train_r.split("–")[0].strip()) if "–" in train_r else 2000
        max_year = int(future_r.split("–")[1].strip()) if "–" in future_r else 2020
        return (min_year, max_year)
    except Exception:
        return (2000, 2020)


def run_simulation_and_store(
    dataset_name: str,
    data: dict,
    models: dict,
    params: DriftParams,
    model_override: str | None = None,
) -> dict:
    return simulate_drift(
        models,
        data["X_val"], data["y_val"],
        data["X_future"], data["y_future"],
        params,
        future_years=data.get("future_years"),
        future_months=data.get("future_months"),
        model_override=model_override,
    )


def _get_feature_for_drift_chart(dataset_name: str, train_df, future_df) -> str | None:
    """Return a feature name for the feature distribution chart (e.g. debt-to-income style)."""
    num_cols, cat_cols = get_preprocessor_config(dataset_name)
    candidates = [c for c in (num_cols + cat_cols) if c in train_df.columns and c in future_df.columns]
    for name in ["DebtRatio", "dti", "AMT_CREDIT", "AMT_INCOME_TOTAL", "MonthlyIncome"]:
        if name in candidates:
            return name
    return candidates[0] if candidates else None


def render_dataset_tab(dataset_name: str) -> None:
    key_prefix = dataset_name.replace(" ", "_").lower()
    raw_path = ROOT / "data" / "raw"
    cached = _get_cached_data(dataset_name, st.session_state.get(SESSION_CUTOFF))
    if cached:
        min_year, max_year = _parse_year_range_from_data(cached)
    else:
        min_year, max_year = get_dataset_year_range(dataset_name, raw_path)
    slider_min = min_year + 5
    slider_max = max_year - 4
    default_cutoff = max(slider_min, min(2014, slider_max))

    train_cutoff_year = st.sidebar.slider(
        "Training Cutoff Year",
        min_value=slider_min,
        max_value=slider_max,
        value=st.session_state.get(SESSION_CUTOFF) or default_cutoff,
        step=1,
        key=f"{key_prefix}_cutoff_year",
    )

    cached_data = _get_cached_data(dataset_name, train_cutoff_year)
    if cached_data is None:
        try:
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

    cached_models = _get_cached_models(dataset_name, train_cutoff_year)
    if cached_models is None:
        disk_models, disk_baseline = _load_models_and_baseline_from_disk(dataset_name, train_cutoff_year)
        if disk_models is not None and disk_baseline is not None:
            cached_models = disk_models
            st.session_state[SESSION_MODELS] = disk_models
            st.session_state[SESSION_BASELINE_PREDICTIONS] = disk_baseline
            st.session_state[SESSION_DATASET] = dataset_name
            st.session_state[SESSION_CUTOFF] = train_cutoff_year
        else:
            import datetime
            cached_models = get_trained_models_cached(dataset_name, train_cutoff_year)
            st.session_state[SESSION_MODELS] = cached_models
            baseline = compute_baseline_predictions(
                cached_models, data["X_val"], data["y_val"], data["X_future"], data["y_future"]
            )
            st.session_state[SESSION_BASELINE_PREDICTIONS] = baseline
            _save_models_and_baseline_to_disk(dataset_name, train_cutoff_year, cached_models, baseline)
            st.session_state[SESSION_SIMULATION_RESULT] = None
            st.session_state[SESSION_DRIFT_PARAMS] = DriftParams(
                noise_level=0.0, downturn_severity=0.0, downturn_speed="Gradual",
                random_state=RANDOM_SEED, drift_start_year=None, drift_start_month=None,
            )
    models = cached_models

    available_models = [m for m in MODEL_NAMES if m in models]
    if not available_models:
        available_models = list(models.keys())[:3]

    # -------- Top control panel --------
    st.markdown("### Control panel")
    col_m, col_s, col_btn = st.columns([1, 1, 1])
    with col_m:
        _current = st.session_state.get(SESSION_SELECTED_MODEL)
        _idx = available_models.index(_current) if _current in available_models else 0
        selected_model = st.selectbox(
            "Model",
            options=available_models,
            index=_idx,
            key="top_model_selector",
        )
        st.session_state[SESSION_SELECTED_MODEL] = selected_model
    with col_s:
        scenario_labels = [s[0] for s in MONITORING_SCENARIOS]
        scenario_idx = st.selectbox(
            "Scenario",
            options=range(len(MONITORING_SCENARIOS)),
            format_func=lambda i: scenario_labels[i],
            key="top_scenario",
        )
    with col_btn:
        run_clicked = st.button("Run Scenario", type="primary", key=f"{key_prefix}_run_scenario")

    # Custom sliders when Custom is selected
    if scenario_idx == 4:  # Custom
        st.markdown("**Custom drift parameters**")
        c1, c2, c3 = st.columns(3)
        with c1:
            data_quality_pct = st.slider("Data Quality Degradation (%)", 0, 6, 0, 1, key=f"{key_prefix}_data_quality")
        with c2:
            economic_stress_pct = st.slider("Economic Stress (%)", 0, 10, 0, 1, key=f"{key_prefix}_economic_stress")
        with c3:
            borrower_mix_pct = st.slider("Borrower Mix Shift (%)", 0, 10, 0, 1, key=f"{key_prefix}_borrower_mix")
        noise_level = data_quality_pct / 100.0 + borrower_mix_pct / 100.0 * 0.5
        downturn_severity = economic_stress_pct / 100.0
    else:
        _, noise_level, downturn_severity, _ = MONITORING_SCENARIOS[scenario_idx]

    # Drift start: default May (index 4) for optional marker
    data_min_year, data_max_year = _parse_year_range_from_data(data)
    future_years_arr = data.get("future_years")
    future_months_arr = data.get("future_months")
    n_future = len(np.asarray(data["y_future"]).ravel())
    drift_start_year = int(np.min(future_years_arr)) if future_years_arr is not None and len(future_years_arr) == n_future else data_min_year
    drift_start_month = 4  # May (0-indexed)

    params = DriftParams(
        noise_level=noise_level,
        downturn_severity=downturn_severity,
        downturn_speed="Gradual",
        random_state=RANDOM_SEED,
        drift_start_year=drift_start_year,
        drift_start_month=drift_start_month,
    )

    # Run simulation only when Run Scenario is clicked
    if run_clicked:
        result = run_simulation_and_store(dataset_name, data, models, params, model_override=selected_model)
        if SESSION_SIMULATION_CACHE not in st.session_state:
            st.session_state[SESSION_SIMULATION_CACHE] = {}
        st.session_state[SESSION_SIMULATION_CACHE][selected_model] = result
        st.session_state[SESSION_SIMULATION_RESULT] = result
        st.session_state[SESSION_DRIFT_PARAMS] = params
        st.rerun()

    # Use cached simulation result or fall back to baseline (no drift)
    sim_cache = st.session_state.get(SESSION_SIMULATION_CACHE) or {}
    simulation_result = sim_cache.get(selected_model)
    if simulation_result is None:
        simulation_result = st.session_state.get(SESSION_SIMULATION_RESULT)
    if simulation_result is None or selected_model not in simulation_result:
        baseline_preds = st.session_state.get(SESSION_BASELINE_PREDICTIONS)
        if baseline_preds and selected_model in baseline_preds:
            simulation_result = {selected_model: baseline_preds[selected_model]}
        else:
            simulation_result = None
    else:
        simulation_result = {selected_model: simulation_result[selected_model]}

    if simulation_result is None:
        st.warning("No predictions yet. Click **Run Scenario** to apply the selected scenario.")
        return

    simulation_result = {selected_model: simulation_result[selected_model]}
    y_future = np.asarray(data["y_future"]).ravel()
    p_future = np.clip(np.asarray(simulation_result[selected_model]["p_future"]).ravel(), 0.0, 1.0)

    # -------- 12-month OOS: assign each sample to a month index 0..11 --------
    if future_years_arr is not None and future_months_arr is not None and len(future_years_arr) == n_future:
        periods = list(zip(future_years_arr.ravel(), np.asarray(future_months_arr).ravel()))
        unique_periods = sorted(set(periods))
        last_12 = unique_periods[-12:] if len(unique_periods) >= 12 else unique_periods
        period_to_idx = {p: i for i, p in enumerate(last_12)}
        month_indices = np.array([period_to_idx.get(p, 0) for p in periods])
    else:
        # No month info: bucket by row into 12 groups
        month_indices = np.minimum(np.arange(n_future) * 12 // max(1, n_future), 11)
        last_12 = list(range(12))

    n_months = len(last_12)
    month_labels = MONTH_LABELS[:n_months]

    brier_by_month = []
    for m in range(n_months):
        mask = month_indices == m
        if mask.sum() > 0:
            brier_by_month.append(safe_brier_score(y_future[mask], p_future[mask]))
        else:
            brier_by_month.append(np.nan)

    # Baseline Brier = training Brier (spec)
    p_train = _prob_positive_class(models[selected_model], data["X_train"])
    y_train = np.asarray(data["y_train"]).ravel()
    baseline_brier = float(safe_brier_score(y_train, p_train))
    monitor_threshold = baseline_brier * 1.10
    retrain_threshold = baseline_brier * 1.20

    # Status from latest month
    latest_brier = next((b for b in reversed(brier_by_month) if not np.isnan(b)), baseline_brier)
    if latest_brier <= monitor_threshold:
        status_label = "Stable"
    elif latest_brier <= retrain_threshold:
        status_label = "Monitoring Alert"
    else:
        status_label = "Retraining Recommended"

    # -------- System Status Panel --------
    st.markdown("---")
    if status_label == "Stable":
        st.success(f"**STATUS: {status_label}**")
    elif status_label == "Monitoring Alert":
        st.warning(f"**STATUS: {status_label}**")
    else:
        st.error(f"**STATUS: {status_label}**")
    st.markdown("---")

    # -------- Chart 1: Model Calibration Monitoring (Brier Score) --------
    st.subheader("Model Calibration Monitoring (Brier Score)")
    fig_brier = go.Figure()

    # Segmented line: green / orange / red by threshold (segments connect at boundaries)
    seg_x, seg_y, seg_color = [], [], []
    for i in range(n_months):
        b = brier_by_month[i]
        if np.isnan(b):
            continue
        c = "green" if b <= monitor_threshold else ("orange" if b <= retrain_threshold else "red")
        seg_x.append(i)
        seg_y.append(float(b))
        seg_color.append(c)
    if len(seg_x) >= 1:
        prev_end = None
        idx = 0
        while idx < len(seg_x):
            j = idx
            while j + 1 < len(seg_x) and seg_color[j + 1] == seg_color[idx]:
                j += 1
            x_slice = list(seg_x[idx : j + 1])
            y_slice = list(seg_y[idx : j + 1])
            if prev_end is not None:
                x_slice = [prev_end[0]] + x_slice
                y_slice = [prev_end[1]] + y_slice
            fig_brier.add_trace(
                go.Scatter(
                    x=x_slice,
                    y=y_slice,
                    mode="lines+markers",
                    line=dict(color=seg_color[idx], width=2),
                    marker=dict(size=6),
                    name="Brier",
                    showlegend=False,
                )
            )
            prev_end = (seg_x[j], seg_y[j])
            idx = j + 1

    # Drift indicator annotations at first threshold crossings
    first_inv_idx = next((i for i in range(n_months) if not np.isnan(brier_by_month[i]) and brier_by_month[i] >= monitor_threshold), None)
    first_retrain_idx = next((i for i in range(n_months) if not np.isnan(brier_by_month[i]) and brier_by_month[i] >= retrain_threshold), None)
    if first_inv_idx is not None:
        b_inv = float(brier_by_month[first_inv_idx])
        fig_brier.add_annotation(
            x=first_inv_idx,
            y=b_inv,
            text="⚠ Calibration degrading",
            showarrow=True,
            arrowhead=2,
            ax=0,
            ay=-40,
            font=dict(size=10, color="orange"),
        )
    if first_retrain_idx is not None:
        b_ret = float(brier_by_month[first_retrain_idx])
        fig_brier.add_annotation(
            x=first_retrain_idx,
            y=b_ret,
            text="🔁 Retraining Recommended",
            showarrow=True,
            arrowhead=2,
            ax=0,
            ay=-40,
            font=dict(size=10, color="red"),
        )

    fig_brier.add_hline(y=baseline_brier, line_dash="solid", line_color="blue", annotation_text="Baseline Brier Score")
    fig_brier.add_hline(y=monitor_threshold, line_dash="dash", line_color="orange", annotation_text="Monitoring Alert Threshold")
    fig_brier.add_hline(y=retrain_threshold, line_dash="dash", line_color="red", annotation_text="Retraining Threshold")
    if params.drift_start_month is not None and params.drift_start_month < n_months:
        fig_brier.add_vline(x=params.drift_start_month, line_dash="dot", line_color="gray", annotation_text="Economic Stress Begins")
    fig_brier.update_layout(
        xaxis_title="Months",
        yaxis_title="Brier Score (lower is better)",
        height=380,
        xaxis=dict(tickvals=list(range(n_months)), ticktext=month_labels),
        plot_bgcolor="rgba(248,248,248,0.9)",
    )
    st.plotly_chart(fig_brier, use_container_width=True)

    # -------- Chart 2: Prediction Distribution Shift --------
    st.subheader("Prediction Distribution Shift")
    p_train_plot = p_train.ravel()
    fig_pred = go.Figure()
    fig_pred.add_trace(go.Histogram(x=p_train_plot, name="Training", opacity=0.6, nbinsx=30))
    fig_pred.add_trace(go.Histogram(x=p_future, name="Current OOS", opacity=0.6, nbinsx=30))
    fig_pred.update_layout(barmode="overlay", xaxis_title="Predicted default probability", height=320)
    st.plotly_chart(fig_pred, use_container_width=True)

    # -------- Chart 3: Feature Distribution Shift --------
    st.subheader("Feature Distribution Shift (Debt to Income)")
    feat_name = _get_feature_for_drift_chart(dataset_name, data["train_df"], data["future_df"])
    if feat_name:
        train_df = data["train_df"]
        future_df = data["future_df"]
        t_vals = train_df[feat_name].dropna().values
        f_vals = future_df[feat_name].dropna().values
        fig_feat = go.Figure()
        fig_feat.add_trace(go.Histogram(x=t_vals, name="Training", opacity=0.6, nbinsx=30))
        fig_feat.add_trace(go.Histogram(x=f_vals, name="Current OOS", opacity=0.6, nbinsx=30))
        fig_feat.update_layout(barmode="overlay", xaxis_title=feat_name, height=320)
        st.plotly_chart(fig_feat, use_container_width=True)
    else:
        st.caption("No numeric feature available for this dataset.")


DATASET_OPTIONS = [
    DATASET_GIVE_ME_CREDIT,
    DATASET_HOME_CREDIT,
    DATASET_GERMAN,
    DATASET_LENDING_CLUB,
]


def main() -> None:
    if st.sidebar.button("Reload app", key="reload_app"):
        st.rerun()
    st.sidebar.markdown("### Dataset")
    selected = st.sidebar.selectbox("Select dataset", options=DATASET_OPTIONS + ["Results"], key="dataset_selector")

    st.title("Model Monitoring")
    st.markdown(
        "Credit risk model monitoring: **calibration**, **drift detection**, and **retraining alerts** "
        "over a 12‑month out-of-sample window."
    )

    if selected == "Results":
        st.info("Select a dataset to view the monitoring dashboard.")
    else:
        render_dataset_tab(selected)


if __name__ == "__main__":
    main()
