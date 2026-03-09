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
    get_dataset_year_range,
)
from src.year_utils import (
    DEFAULT_MAX_YEAR,
    DEFAULT_MIN_YEAR,
    compute_time_splits,
)
from src.drift_detection import (
    drift_alert,
    kl_divergence,
    population_stability_index,
    psi_per_feature,
    psi_status,
)
from sklearn.metrics import accuracy_score, roc_auc_score

from src.evaluation import (
    compute_calibration_from_predictions,
    plot_calibration_curves,
    rolling_brier_scores,
    safe_brier_score,
)
from src.models import MODEL_NAMES, train_models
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
SESSION_TIME_SPLITS = "dashboard_time_splits"
SESSION_SELECTED_MODEL = "dashboard_selected_model"
SESSION_CURRENT_TIME_YEAR = "dashboard_current_time_year"
SESSION_SIMULATION_CACHE = "dashboard_simulation_cache"  # model_name -> result dict
SESSION_LAST_RETRAINED = "dashboard_last_retrained"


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
    time_splits: dict | None = None,
) -> tuple[float, float, str, int, int, int, int]:
    """
    Render sidebar controls. Returns (noise, downturn, speed, rolling_window, alert_pct,
    drift_start_year, drift_start_month). Preset scenario is linked: selecting a scenario
    updates the drift parameters (noise, downturn %, speed); user can still override via sliders.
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

    # Session state keys for drift params so scenario selection can update them
    _last_scenario_key = f"{key_prefix}_last_scenario_idx"
    _noise_key = f"{key_prefix}_drift_noise_pct"
    _downturn_key = f"{key_prefix}_drift_downturn_pct"
    _speed_key = f"{key_prefix}_drift_speed"

    # When user selects a different scenario, push that scenario's values into drift params
    # and into widget keys so the sliders/selectboxes display the new values immediately
    last_idx = st.session_state.get(_last_scenario_key, -1)
    if scenario_idx != last_idx:
        st.session_state[_last_scenario_key] = scenario_idx
        new_noise = min(20, int(round(noise_pct * 100)))
        new_downturn = min(8, int(round(downturn_pct * 100)))
        new_downturn = new_downturn if new_downturn in DOWNTURN_PCT_OPTIONS else DOWNTURN_PCT_OPTIONS[0]
        new_speed = speed if speed in ("Gradual", "Sudden", "Shock") else "Gradual"
        st.session_state[_noise_key] = new_noise
        st.session_state[_downturn_key] = new_downturn
        st.session_state[_speed_key] = new_speed
        # Force widget keys so Streamlit shows these values on next run
        st.session_state[f"{key_prefix}_noise"] = new_noise
        st.session_state[f"{key_prefix}_downturn_severity"] = new_downturn
        st.session_state[f"{key_prefix}_downturn_speed"] = new_speed

    st.sidebar.markdown("### Drift parameters")
    default_noise = st.session_state.get(_noise_key, min(20, int(round(noise_pct * 100))))
    noise_slider_val = st.sidebar.slider(
        "Feature Noise (%)",
        min_value=0,
        max_value=20,
        value=default_noise,
        step=2,
        help="Covariate drift: 0–20%. Preset scenario updates this; you can override.",
        key=f"{key_prefix}_noise",
    )
    st.session_state[_noise_key] = noise_slider_val
    noise_level = noise_slider_val / 100.0

    default_downturn = st.session_state.get(_downturn_key, min(8, int(round(downturn_pct * 100))))
    if default_downturn not in DOWNTURN_PCT_OPTIONS:
        default_downturn = DOWNTURN_PCT_OPTIONS[0]
    downturn_idx = DOWNTURN_PCT_OPTIONS.index(default_downturn)
    downturn_severity_pct = st.sidebar.selectbox(
        "Economic Downturn Severity (%)",
        options=DOWNTURN_PCT_OPTIONS,
        index=downturn_idx,
        format_func=lambda x: f"{x}%",
        help="Label/concept drift. Preset scenario updates this; you can override.",
        key=f"{key_prefix}_downturn_severity",
    )
    st.session_state[_downturn_key] = downturn_severity_pct
    downturn_severity = downturn_severity_pct / 100.0

    speed_options = ["Gradual", "Sudden", "Shock"]
    default_speed = st.session_state.get(_speed_key, speed if speed in speed_options else "Gradual")
    speed_idx = speed_options.index(default_speed) if default_speed in speed_options else 0
    downturn_speed = st.sidebar.selectbox(
        "Downturn speed",
        options=speed_options,
        index=speed_idx,
        help="Gradual = drift accumulates over time. Sudden = step change. Shock = abrupt spike then recovery. Preset scenario updates this.",
        key=f"{key_prefix}_downturn_speed",
    )
    st.session_state[_speed_key] = downturn_speed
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

    # Drift Start Year — must be inside future holdout window (future_start → future_end)
    if time_splits:
        y1, y2 = time_splits["future_start"], time_splits["future_end"]
    else:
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
        "Drift Start Year",
        min_value=y1,
        max_value=y2,
        value=y1,
        step=1,
        help="Drift begins at this year within the future holdout window.",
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
    model_override: str | None = None,
) -> dict:
    """Run drift simulation for one or all models. Use model_override to run only the selected model."""
    return simulate_drift(
        models,
        data["X_val"],
        data["y_val"],
        data["X_future"],
        data["y_future"],
        params,
        future_years=data.get("future_years"),
        future_months=data.get("future_months"),
        model_override=model_override,
    )


def _parse_year_range_from_data(data: dict) -> tuple[int, int]:
    """Parse min_year, max_year from cached data year_ranges. Fallback to defaults."""
    year_ranges = data.get("year_ranges", {})
    train_r = year_ranges.get(SPLIT_TRAIN, "")
    future_r = year_ranges.get(SPLIT_FUTURE_OOS, "")
    try:
        if "–" in train_r:
            min_year = int(train_r.split("–")[0].strip())
        else:
            min_year = DEFAULT_MIN_YEAR
        if "–" in future_r:
            max_year = int(future_r.split("–")[1].strip())
        else:
            max_year = DEFAULT_MAX_YEAR
        return (min_year, max_year)
    except Exception:
        return (DEFAULT_MIN_YEAR, DEFAULT_MAX_YEAR)


def render_dataset_tab(dataset_name: str) -> None:
    """Load data and models once; run simulation only when 'Run Simulation' is clicked."""
    key_prefix = dataset_name.replace(" ", "_").lower()
    raw_path = ROOT / "data" / "raw"

    # Year range for slider: from cached data if available, else from dataset
    cached = _get_cached_data(dataset_name, st.session_state.get(SESSION_CUTOFF))
    if cached:
        min_year, max_year = _parse_year_range_from_data(cached)
    else:
        min_year, max_year = get_dataset_year_range(dataset_name, raw_path)
    slider_min = min_year + 5
    slider_max = max_year - 4
    default_cutoff = min(2014, slider_max)
    default_cutoff = max(slider_min, default_cutoff)

    # Training cutoff year — all datasets; range min_year+5 to max_year-4
    train_cutoff_year = st.sidebar.slider(
        "Training Cutoff Year",
        min_value=slider_min,
        max_value=slider_max,
        value=st.session_state.get(SESSION_CUTOFF) or default_cutoff,
        step=1,
        help="Training = min_year → cutoff. Validation = cutoff+1 to cutoff+2. Future = cutoff+3 to cutoff+4. Changing cutoff reloads data; click Retrain Models to retrain.",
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
            import datetime
            logger.info("Training models for: %s", dataset_name)
            cached_models = get_trained_models_cached(dataset_name, train_cutoff_year)
            st.session_state[SESSION_MODELS] = cached_models
            st.session_state[SESSION_LAST_RETRAINED] = datetime.date.today().isoformat()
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

    # Ensure we have the three selector models (may have more in cache)
    available_models = [m for m in MODEL_NAMES if m in models]
    if not available_models:
        available_models = list(models.keys())[:3]

    data_min_year, data_max_year = _parse_year_range_from_data(data)

    # -------- Top panel: Model selector, Scenario, Time, Play, Reset --------
    st.markdown("### Control panel")
    col_m, col_s, col_t, col_btn = st.columns([2, 2, 2, 2])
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
        scenario_labels = [s[0] for s in SCENARIOS]
        scenario_idx = st.selectbox("Scenario", options=range(len(SCENARIOS)), format_func=lambda i: scenario_labels[i], key="top_scenario")
    with col_t:
        future_years_arr = data.get("future_years")
        if future_years_arr is not None and len(future_years_arr) > 0:
            time_min, time_max = int(np.min(future_years_arr)), int(np.max(future_years_arr))
        else:
            time_min, time_max = data_min_year, data_max_year
        current_time_year = st.slider(
            "Time (year)",
            min_value=time_min,
            max_value=time_max,
            value=st.session_state.get(SESSION_CURRENT_TIME_YEAR, time_max),
            step=1,
            key="top_time_slider",
        )
        st.session_state[SESSION_CURRENT_TIME_YEAR] = current_time_year
    with col_btn:
        run_clicked = st.button("Play Simulation", type="primary", key="top_run_sim")
        reset_clicked = st.button("Reset", key="top_reset")
        if reset_clicked:
            st.session_state[SESSION_CURRENT_TIME_YEAR] = time_min
            st.rerun()
    st.divider()

    # Model summary panel
    st.markdown("#### Model summary")
    y_val_arr = np.asarray(data["y_val"]).ravel()
    X_val_arr = data["X_val"]
    training_auc = training_brier = None
    if selected_model in models:
        from src.evaluation.metrics import safe_brier_score as _brier
        p_val = _prob_positive_class(models[selected_model], X_val_arr)
        training_brier = _brier(y_val_arr, p_val)
        try:
            training_auc = roc_auc_score(y_val_arr, p_val)
        except Exception:
            training_auc = float("nan")
    last_retrained = st.session_state.get(SESSION_LAST_RETRAINED, "—")
    if last_retrained == "—" and st.session_state.get(SESSION_MODELS):
        import datetime
        st.session_state[SESSION_LAST_RETRAINED] = datetime.date.today().isoformat()
        last_retrained = st.session_state[SESSION_LAST_RETRAINED]
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Model", selected_model)
    with c2:
        st.metric("Training AUC", f"{training_auc:.3f}" if training_auc is not None else "—")
    with c3:
        st.metric("Training Brier Score", f"{training_brier:.4f}" if training_brier is not None else "—")
    st.caption(f"Last retrained: {last_retrained}")
    st.divider()

    # Time splits for lifecycle and drift start range (data_min_year, data_max_year already set above)
    time_splits = compute_time_splits(data_min_year, data_max_year, train_cutoff_year)

    # 3) Controls (sliders do not trigger simulation)
    (
        noise_level, downturn_severity, downturn_speed, window, alert_percentile,
        drift_start_year, drift_start_month,
    ) = render_controls(key_prefix, dataset_name, data["year_ranges"], time_splits)

    # 4) Run simulation: Play Simulation (top) or Run Simulation (sidebar); single-model via model_override
    if run_clicked:
        params = DriftParams(
            noise_level=noise_level,
            downturn_severity=downturn_severity,
            downturn_speed=downturn_speed,
            random_state=RANDOM_SEED,
            drift_start_year=drift_start_year,
            drift_start_month=drift_start_month,
        )
        result = run_simulation_and_store(dataset_name, data, models, params, model_override=selected_model)
        if SESSION_SIMULATION_CACHE not in st.session_state:
            st.session_state[SESSION_SIMULATION_CACHE] = {}
        st.session_state[SESSION_SIMULATION_CACHE][selected_model] = result
        st.session_state[SESSION_SIMULATION_RESULT] = result
        st.session_state[SESSION_DRIFT_PARAMS] = params
        st.rerun()
    if st.sidebar.button("Run Simulation", key=f"{key_prefix}_run_sim", type="primary"):
        params = DriftParams(
            noise_level=noise_level,
            downturn_severity=downturn_severity,
            downturn_speed=downturn_speed,
            random_state=RANDOM_SEED,
            drift_start_year=drift_start_year,
            drift_start_month=drift_start_month,
        )
        result = run_simulation_and_store(dataset_name, data, models, params, model_override=selected_model)
        if SESSION_SIMULATION_CACHE not in st.session_state:
            st.session_state[SESSION_SIMULATION_CACHE] = {}
        st.session_state[SESSION_SIMULATION_CACHE][selected_model] = result
        st.session_state[SESSION_SIMULATION_RESULT] = result
        st.session_state[SESSION_DRIFT_PARAMS] = params
        st.rerun()

    # 5) What to show: simulation result for selected model (from cache or last run), else baseline for that model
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
        st.warning("No predictions yet. Click **Play Simulation** or **Run Simulation** after training.")
        return

    # Determine if we're showing baseline (no drift) or simulated drift for selected model
    sim_cache = st.session_state.get(SESSION_SIMULATION_CACHE) or {}
    is_baseline = sim_cache.get(selected_model) is None

    # Dataset and Time Range at top
    data_min_year, data_max_year = _parse_year_range_from_data(data)
    st.markdown(f"**Dataset:** {dataset_name}")
    st.markdown(f"**Time Range:** {data_min_year}–{data_max_year}")
    st.divider()

    # 6) Model Lifecycle (Training → Validation OOS → Future Holdout OOS; no production stage)
    year_ranges = data.get("year_ranges", {})
    train_range = year_ranges.get(SPLIT_TRAIN, "—")
    val_range = year_ranges.get(SPLIT_VALIDATION_OOS, "—")
    future_range = year_ranges.get(SPLIT_FUTURE_OOS, "—")
    time_splits = compute_time_splits(data_min_year, data_max_year, train_cutoff_year)
    st.session_state[SESSION_TIME_SPLITS] = time_splits

    st.subheader("Model Lifecycle")
    st.markdown(
        f"**Training Period:** {train_range}  \n"
        f"**Validation (Out-of-Sample):** {val_range}  \n"
        f"**Future Holdout (Out-of-Sample):** {future_range}"
    )
    try:
        t1, t2 = time_splits["training_start"], time_splits["training_end"]
        v1, v2 = time_splits["validation_start"], time_splits["validation_end"]
        f1, f2 = time_splits["future_start"], time_splits["future_end"]
        y_min, y_max = t1, f2
        fig_timeline = go.Figure()
        fig_timeline.add_shape(type="rect", x0=t1, x1=t2+0.5, y0=0, y1=1, line=dict(width=0), fillcolor="rgba(31,119,180,0.4)")
        fig_timeline.add_shape(type="rect", x0=v1, x1=v2+0.5, y0=0, y1=1, line=dict(width=0), fillcolor="rgba(255,127,14,0.4)")
        fig_timeline.add_shape(type="rect", x0=f1, x1=f2+0.5, y0=0, y1=1, line=dict(width=0), fillcolor="rgba(44,160,44,0.4)")
        year_ticks = list(range(int(y_min), int(y_max) + 1))
        fig_timeline.update_layout(
            xaxis=dict(
                range=[y_min, y_max],
                title="Year",
                tickvals=year_ticks,
                ticktext=[str(y) for y in year_ticks],
            ),
            yaxis=dict(showticklabels=False, range=[-0.1, 1.1]),
            height=120,
            margin=dict(t=10, b=30),
            showlegend=False,
        )
        fig_timeline.add_annotation(x=(t1+t2)/2, y=0.5, text="Training", showarrow=False, font=dict(size=11))
        fig_timeline.add_annotation(x=(v1+v2)/2, y=0.5, text="Validation (OOS)", showarrow=False, font=dict(size=11))
        fig_timeline.add_annotation(x=(f1+f2)/2, y=0.5, text="Future Holdout (OOS)", showarrow=False, font=dict(size=11))
        st.plotly_chart(fig_timeline, use_container_width=True)
    except Exception:
        pass
    st.caption(
        "The model is trained on historical data, validated on unseen data, and evaluated on future out-of-sample "
        "data where simulated distribution shift is introduced. This dashboard does not represent a production deployment."
    )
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
            year_ticks = [int(y) for y in uniq_y]
            fig_label.update_layout(
                title="Default Rate vs Year",
                xaxis_title="Year",
                yaxis_title="Default rate",
                height=300,
            )
            fig_label.update_xaxis(tickvals=year_ticks, ticktext=[str(y) for y in year_ticks])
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
    if baseline_preds and selected_model in baseline_preds:
        bl_y_val = np.asarray(data["y_val"]).ravel()
        p = np.clip(np.asarray(baseline_preds[selected_model]["p_val"]).ravel(), 0.0, 1.0)
        pred = (p >= 0.5).astype(np.int32)
        bl_metrics_val = {selected_model: {"brier": safe_brier_score(bl_y_val, p), "accuracy": float(accuracy_score(bl_y_val, pred))}}
        st.markdown("**Baseline (validation set, no drift)** — Brier / Accuracy")
        st.caption(f"{selected_model}: {bl_metrics_val[selected_model]['brier']:.3f} / {bl_metrics_val[selected_model]['accuracy']:.3f}")
    st.markdown("**Current (future holdout)**" + (" — no drift" if is_baseline else " — with drift applied"))

    # Alert logic: compare current Brier to baseline; alert on degradation
    if baseline_future and selected_model in baseline_future:
        base_brier = float(baseline_future[selected_model]["brier"])
        inv_thresh = base_brier * 1.15
        retrain_thresh = base_brier * 1.30
    else:
        brier_vals = [metrics_val[n]["brier"] for n in simulation_result]
        inv_thresh = max(float(np.percentile(brier_vals, alert_percentile)), 0.15)
        retrain_thresh = max(inv_thresh + 0.05, 0.25)

    m = metrics_future.get(selected_model, {})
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
    if selected_model in baseline_future:
        d_b = b - baseline_future[selected_model]["brier"]
        d_a = acc - baseline_future[selected_model]["accuracy"]
        delta = f" (ΔBrier {d_b:+.3f}, ΔAcc {d_a:+.3f})"
    st.caption(f"{selected_model} — Brier: {b:.4f}, Accuracy: {acc:.4f}{delta}")

    # Alerts (tied to selected model)
    st.subheader("Alerts")
    alerts = []
    if status == "Retrain Recommended":
        alerts.append("⛔ **Retraining recommended** (Brier above threshold)")
    elif status == "Investigate Drift":
        alerts.append("⚠ **Investigate drift** (Brier degradation)")
    if baseline_future and selected_model in baseline_future and b > baseline_future[selected_model]["brier"] * 1.1:
        alerts.append("📉 **Calibration degrading** (Brier increase vs baseline)")
    _num, _cat = get_preprocessor_config(dataset_name)
    _feat = [c for c in (_num + _cat) if c in data["train_df"].columns and c in data["future_df"].columns]
    _top_psi = psi_per_feature(data["train_df"], data["future_df"], _feat, top_n=1) if _feat else []
    if _top_psi and _top_psi[0][1] > 0.2:
        alerts.append("📊 **Feature drift detected** (PSI > 0.2 on top feature)")
    elif _top_psi and _top_psi[0][1] > 0.1:
        alerts.append("📊 **Moderate feature drift** (PSI > 0.1)")
    if not alerts:
        alerts.append("✔ No alerts")
    for a in alerts:
        st.markdown(a)

    # 8) Model stability (single model)
    st.subheader("Model stability under drift")
    if baseline_future and metrics_future and selected_model in baseline_future and selected_model in metrics_future:
        b_base = baseline_future[selected_model]["brier"]
        b_curr = metrics_future[selected_model]["brier"]
        delta_b = b_curr - b_base
        st.caption(f"ΔBrier = {delta_b:+.4f} (baseline {b_base:.4f} → current {b_curr:.4f}). Lower degradation indicates better robustness.")

    # 9) Calibration under distribution shift: one line, x-axis = years (Validation then Future Holdout)
    st.subheader("Probability Calibration Under Distribution Shift")
    val_years_arr = data.get("val_years")
    future_years_arr = data.get("future_years")
    y_val_arr = np.asarray(data["y_val"]).ravel()
    y_future_arr = np.asarray(data["y_future"]).ravel()
    baseline_preds_cal = st.session_state.get(SESSION_BASELINE_PREDICTIONS)
    if val_years_arr is not None and future_years_arr is not None and len(simulation_result) > 0:
        name = list(simulation_result.keys())[0]
        p_val = np.asarray(baseline_preds_cal[name]["p_val"]).ravel() if baseline_preds_cal and name in baseline_preds_cal else None
        p_future = np.asarray(simulation_result[name]["p_future"]).ravel()
        if p_val is not None and len(p_val) == len(y_val_arr) and len(p_future) == len(y_future_arr):
            # Brier score per year (validation years then future years) — one line, years on x-axis
            years_list = []
            brier_list = []
            for yr in sorted(np.unique(val_years_arr)):
                mask = val_years_arr == yr
                if mask.sum() > 0:
                    years_list.append(int(yr))
                    brier_list.append(safe_brier_score(y_val_arr[mask], p_val[mask]))
            for yr in sorted(np.unique(future_years_arr)):
                mask = future_years_arr == yr
                if mask.sum() > 0:
                    years_list.append(int(yr))
                    brier_list.append(safe_brier_score(y_future_arr[mask], p_future[mask]))
            if years_list and brier_list:
                fig_cal = go.Figure()
                fig_cal.add_trace(go.Scatter(x=years_list, y=brier_list, mode="lines+markers", name="Brier score", line=dict(width=2)))
                fig_cal.update_layout(
                    title="Probability Calibration Under Distribution Shift",
                    xaxis_title="Year",
                    yaxis_title="Brier Score",
                    height=400,
                )
                fig_cal.update_xaxis(tickvals=years_list, ticktext=[str(y) for y in years_list])
                st.plotly_chart(fig_cal, use_container_width=True)
        else:
            # Fallback: future years only (e.g. no val_years)
            uniq_fy = sorted(np.unique(future_years_arr))
            if uniq_fy and len(p_future) == len(y_future_arr):
                years_list = [int(yr) for yr in uniq_fy]
                brier_list = [safe_brier_score(y_future_arr[future_years_arr == yr], p_future[future_years_arr == yr]) for yr in uniq_fy]
                if brier_list:
                    fig_cal = go.Figure()
                    fig_cal.add_trace(go.Scatter(x=years_list, y=brier_list, mode="lines+markers", name="Brier score", line=dict(width=2)))
                    fig_cal.update_layout(
                        title="Probability Calibration Under Distribution Shift",
                        xaxis_title="Year",
                        yaxis_title="Brier Score",
                        height=400,
                    )
                    fig_cal.update_xaxis(tickvals=years_list, ticktext=[str(y) for y in years_list])
                    st.plotly_chart(fig_cal, use_container_width=True)
    st.caption("Brier score by year across Validation (OOS) and Future Holdout (OOS). Worsening calibration increases Brier and indicates concept drift.")

    # 9) Model Performance Over Time — key visualization: Brier Score vs Year with lifecycle markers
    st.subheader("Model Performance Over Time")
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
    for name in simulation_result:
        p_f = simulation_result[name]["p_future"]
        briers = rolling_brier_scores(y_future, p_f, win)
        fig.add_trace(go.Scatter(x=x_years, y=briers, name=name, mode="lines"))
    # Vertical line at current simulation time
    fig.add_vline(x=current_time_year, line_dash="solid", line_color="purple", annotation_text="Current time")
    ts = st.session_state.get(SESSION_TIME_SPLITS) or time_splits
    if ts:
        fig.add_vline(x=ts["training_end"], line_dash="dot", line_color="blue", annotation_text="Training Cutoff")
        fig.add_vline(x=ts["validation_start"], line_dash="dot", line_color="orange", annotation_text="Validation Start")
        fig.add_vline(x=ts["future_start"], line_dash="dot", line_color="green", annotation_text="Future Holdout Start")
    drift_params = st.session_state.get(SESSION_DRIFT_PARAMS)
    if drift_params and getattr(drift_params, "drift_start_year", None) is not None and len(x_years) > 0:
        drift_x = float(drift_params.drift_start_year)
        if getattr(drift_params, "drift_start_month", None) is not None:
            drift_x += (float(drift_params.drift_start_month) + 1) / 12.0
        fig.add_vline(x=drift_x, line_dash="dash", line_color="red", annotation_text="Drift Begins")
    year_ticks = list(range(int(np.floor(x_years.min())), int(np.ceil(x_years.max())) + 1)) if len(x_years) > 0 else []
    fig.update_layout(
        title="Brier Score vs Year",
        xaxis_title="Year",
        yaxis_title="Brier Score",
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        height=400,
    )
    if year_ticks:
        fig.update_xaxis(tickvals=year_ticks, ticktext=[str(y) for y in year_ticks])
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
            year_ticks = [int(y) for y in years_psi]
            fig_psi.update_layout(
                title="Drift Detection Metrics Over Time (PSI vs Year)",
                xaxis_title="Year",
                yaxis_title="PSI",
                height=350,
            )
            fig_psi.update_xaxis(tickvals=year_ticks, ticktext=[str(y) for y in year_ticks])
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
    with st.expander("Why Monitor Brier Score?"):
        st.markdown(
            "**Brier Score** measures **probability calibration** and **predictive accuracy** (mean squared error "
            "between predicted probability and outcome). It rewards both calibration (probabilities match observed "
            "frequencies) and discrimination. When distribution shifts, calibration often worsens first, "
            "so rising Brier Score is an early signal to investigate or retrain."
        )

    if selected == "Results":
        st.subheader("Aggregate Results")
        st.markdown("Model stability ranking and cross-dataset comparison can be extended here.")
        st.info("Select a dataset, then choose a model and click **Play Simulation** to run the single-model drift simulation.")
    else:
        render_dataset_tab(selected)


if __name__ == "__main__":
    main()
