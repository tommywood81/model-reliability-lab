"""
Load and split datasets for the ML Monitoring Dashboard.
Uses forward chronological splits: Training (up to cutoff), Validation (cutoff+1 to cutoff+2),
Future Holdout (cutoff+3 to cutoff+4). When no cutoff is given, uses last 4 years for val/future.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from src.config import (
    DATA_RAW,
    DATASET_GERMAN,
    DATASET_GIVE_ME_CREDIT,
    DATASET_HOME_CREDIT,
    DATASET_LENDING_CLUB,
)
from src.year_utils import (
    DEFAULT_MAX_YEAR,
    DEFAULT_MIN_YEAR,
    compute_time_splits,
    get_year_range,
)

# Split labels
SPLIT_TRAIN = "train"
SPLIT_VALIDATION_OOS = "validation_oos"
SPLIT_FUTURE_OOS = "future_oos"

# Synthetic temporal split: first 6 pseudo-years → train, next 2 → validation, last 2 → future
SYNTHETIC_TOTAL_YEARS = 10
SYNTHETIC_TRAIN_YEARS = 6
SYNTHETIC_VAL_YEARS = 2
SYNTHETIC_FUTURE_YEARS = 2


def create_temporal_split(
    df: pd.DataFrame,
    time_column: str | None = None,
    train_cutoff_year: int | None = None,
    min_year: int | None = None,
    max_year: int | None = None,
) -> Tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, str],
    np.ndarray, np.ndarray, np.ndarray,
    np.ndarray | None, np.ndarray | None, np.ndarray | None,
]:
    """
    Split DataFrame into train, validation_oos, future_oos by forward chronology.

    With time_column and optional train_cutoff_year:
      - Train: year <= train_cutoff_year (default: max_year - 4)
      - Validation: cutoff+1 to cutoff+2
      - Future: cutoff+3 to cutoff+4
    Without time_column: synthetic periods 6/2/2.

    Returns:
      (train_df, val_df, future_df, year_ranges,
       train_years, val_years, future_years,
       train_months, val_months, future_months).
    Months are 0-11 or None when not available.
    """
    df = df.copy()
    train_months: np.ndarray | None = None
    val_months: np.ndarray | None = None
    future_months: np.ndarray | None = None

    if time_column is not None and time_column in df.columns:
        ser = df[time_column]
        if pd.api.types.is_datetime64_any_dtype(ser):
            years = ser.dt.year
            months = ser.dt.month - 1  # 0-11
        else:
            dt = pd.to_datetime(ser, errors="coerce")
            years = dt.dt.year
            months = dt.dt.month - 1
        years = years.dropna().astype(int)
        df["_year"] = years
        df["_month"] = months.reindex(df.index).fillna(0).astype(int)
        df = df.dropna(subset=["_year"]).sort_values("_year").reset_index(drop=True)
        unique_years = sorted(df["_year"].unique())
        if len(unique_years) < 6:
            raise ValueError(
                f"Need at least 6 distinct years for temporal split, got {len(unique_years)}"
            )
        max_year = unique_years[-1]
        if train_cutoff_year is not None:
            cutoff = train_cutoff_year
            if cutoff < unique_years[0] or cutoff > max_year - 4:
                cutoff = max_year - 4
        else:
            cutoff = max_year - 4
        train_years_list = [y for y in unique_years if y <= cutoff]
        val_years_list = [y for y in unique_years if cutoff + 1 <= y <= cutoff + 2]
        future_years_list = [y for y in unique_years if cutoff + 3 <= y <= cutoff + 4]
        train_df = df[df["_year"].isin(train_years_list)].copy()
        val_df = df[df["_year"].isin(val_years_list)].copy()
        future_df = df[df["_year"].isin(future_years_list)].copy()
        year_ranges = {
            SPLIT_TRAIN: f"{min(train_years_list)}–{max(train_years_list)}" if train_years_list else "—",
            SPLIT_VALIDATION_OOS: f"{min(val_years_list)}–{max(val_years_list)}" if val_years_list else "—",
            SPLIT_FUTURE_OOS: f"{min(future_years_list)}–{max(future_years_list)}" if future_years_list else "—",
        }
        train_years_arr = train_df["_year"].values
        val_years_arr = val_df["_year"].values
        future_years_arr = future_df["_year"].values
        train_months = train_df["_month"].values
        val_months = val_df["_month"].values
        future_months = future_df["_month"].values
    else:
        # Synthetic: no time column. Map rows to years in [min_year, max_year] by training_cutoff.
        n = len(df)
        use_min = min_year if min_year is not None else DEFAULT_MIN_YEAR
        use_max = max_year if max_year is not None else DEFAULT_MAX_YEAR
        cutoff = train_cutoff_year
        if cutoff is None or cutoff < use_min + 5 or cutoff > use_max - 4:
            cutoff = use_max - 4
        splits = compute_time_splits(use_min, use_max, cutoff)
        n_train_years = splits["training_end"] - splits["training_start"] + 1
        n_val_years = 2
        n_future_years = 2
        n_total = n_train_years + n_val_years + n_future_years
        n_train = max(1, int(n * n_train_years / n_total))
        n_val = max(1, int(n * n_val_years / n_total))
        n_future = n - n_train - n_val
        if n_future < 1:
            n_future = 1
            n_val = n - n_train - 1
        idx = np.arange(n)
        train_idx = idx[:n_train]
        val_idx = idx[n_train : n_train + n_val]
        future_idx = idx[n_train + n_val :]
        # Assign years within each segment (spread across years for charts)
        def assign_years(indices: np.ndarray, start_year: int, end_year: int) -> np.ndarray:
            n_seg = len(indices)
            years_seg = end_year - start_year + 1
            return start_year + (np.arange(n_seg) % years_seg)
        train_df = df.iloc[train_idx].copy()
        val_df = df.iloc[val_idx].copy()
        future_df = df.iloc[future_idx].copy()
        train_df["_year"] = assign_years(train_idx, splits["training_start"], splits["training_end"])
        val_df["_year"] = assign_years(val_idx, splits["validation_start"], splits["validation_end"])
        future_df["_year"] = assign_years(future_idx, splits["future_start"], splits["future_end"])
        train_years_arr = train_df["_year"].values
        val_years_arr = val_df["_year"].values
        future_years_arr = future_df["_year"].values
        year_ranges = {
            SPLIT_TRAIN: splits["training"],
            SPLIT_VALIDATION_OOS: splits["validation"],
            SPLIT_FUTURE_OOS: splits["future_holdout"],
        }

    for d in (train_df, val_df, future_df):
        d.drop(columns=["_year", "_month"], errors="ignore", inplace=True)

    train_df["dataset_split"] = SPLIT_TRAIN
    val_df["dataset_split"] = SPLIT_VALIDATION_OOS
    future_df["dataset_split"] = SPLIT_FUTURE_OOS

    if train_df.empty or val_df.empty or future_df.empty:
        raise ValueError(
            "Temporal splits produced empty sets. Need sufficient data for train/validation/future."
        )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        future_df.reset_index(drop=True),
        year_ranges,
        train_years_arr,
        val_years_arr,
        future_years_arr,
        train_months,
        val_months,
        future_months,
    )


def load_give_me_some_credit(
    data_dir: Path = DATA_RAW,
    train_cutoff_year: int | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, str], np.ndarray, np.ndarray, np.ndarray, None, None, None]:
    """
    Load Give Me Some Credit (cs-training.csv).
    Target: SeriousDlqin2yrs (1=default, 0=repaid).
    No time column; uses get_year_range for display range and maps rows to years by training_cutoff.
    """
    path = data_dir / "cs-training.csv"
    if not path.exists():
        raise FileNotFoundError(f"Expected {path}")
    df = pd.read_csv(path, nrows=150_000)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    df = df.dropna(subset=["SeriousDlqin2yrs"])
    min_y, max_y = get_year_range(df, time_column=None)
    cutoff = train_cutoff_year
    if cutoff is None or cutoff < min_y + 5 or cutoff > max_y - 4:
        cutoff = max_y - 4
    out = create_temporal_split(df, time_column=None, train_cutoff_year=cutoff, min_year=min_y, max_year=max_y)
    return (out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7], out[8], out[9])


def load_home_credit(
    data_dir: Path = DATA_RAW,
    nrows: int | None = 50_000,
    train_cutoff_year: int | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, str], np.ndarray, np.ndarray, np.ndarray, None, None, None]:
    """
    Load Home Credit Default Risk (application_train.csv).
    Target: TARGET (1=default, 0=repaid).
    Uses synthetic temporal split (no year column). train_cutoff_year ignored.
    """
    path = data_dir / "application_train.csv"
    if not path.exists():
        raise FileNotFoundError(f"Expected {path}")
    usecols = [
        "TARGET",
        "AMT_INCOME_TOTAL",
        "AMT_CREDIT",
        "AMT_ANNUITY",
        "AMT_GOODS_PRICE",
        "DAYS_BIRTH",
        "DAYS_EMPLOYED",
        "FLAG_OWN_CAR",
        "FLAG_OWN_REALTY",
        "NAME_INCOME_TYPE",
        "NAME_EDUCATION_TYPE",
        "CNT_CHILDREN",
    ]
    df = pd.read_csv(path, usecols=usecols, nrows=nrows)
    df = df.dropna(subset=["TARGET"])
    min_y, max_y = get_year_range(df, time_column=None)
    cutoff = train_cutoff_year
    if cutoff is None or cutoff < min_y + 5 or cutoff > max_y - 4:
        cutoff = max_y - 4
    out = create_temporal_split(df, time_column=None, train_cutoff_year=cutoff, min_year=min_y, max_year=max_y)
    return (out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7], out[8], out[9])


# German credit: 20 attributes + class (space-separated, no header)
GERMAN_COLUMNS = [
    "status_checking",
    "duration",
    "credit_history",
    "purpose",
    "credit_amount",
    "savings",
    "employment",
    "installment_rate",
    "personal_status",
    "other_parties",
    "residence",
    "property",
    "age",
    "other_plans",
    "housing",
    "n_credits",
    "job",
    "n_dependents",
    "telephone",
    "foreign",
    "class",
]


def load_german_credit(
    data_dir: Path = DATA_RAW,
    train_cutoff_year: int | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, str], np.ndarray, np.ndarray, np.ndarray, None, None, None]:
    """
    Load German Credit (german.data).
    Target: class (1=good, 2=bad). We encode as default=1 when class==2, else 0.
    Uses synthetic temporal split (no year column). train_cutoff_year ignored.
    """
    path = data_dir / "german.data"
    if not path.exists():
        raise FileNotFoundError(f"Expected {path}")
    df = pd.read_csv(
        path,
        sep=" ",
        header=None,
        names=GERMAN_COLUMNS,
    )
    df["TARGET"] = (df["class"] == 2).astype(int)
    df = df.drop(columns=["class"])
    min_y, max_y = get_year_range(df, time_column=None)
    cutoff = train_cutoff_year
    if cutoff is None or cutoff < min_y + 5 or cutoff > max_y - 4:
        cutoff = max_y - 4
    out = create_temporal_split(df, time_column=None, train_cutoff_year=cutoff, min_year=min_y, max_year=max_y)
    return (out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7], out[8], out[9])


# Lending Club: accepted_2007_to_2018Q4.csv — temporal split by issue date
LENDING_CLUB_COLUMNS = [
    "issue_d",
    "loan_amnt",
    "annual_inc",
    "dti",
    "emp_length",
    "fico_range_low",
    "fico_range_high",
    "installment",
    "revol_util",
    "home_ownership",
    "term",
    "loan_status",
]
LENDING_CLUB_DEFAULT_STATUS = "Charged Off"
LENDING_CLUB_PAID_STATUS = "Fully Paid"


def _find_lending_club_csv(data_dir: Path) -> Path:
    """Return path to Lending Club accepted loans CSV."""
    candidates = sorted(data_dir.glob("accepted_2007_to_2018Q4*.csv"))
    if not candidates:
        raise FileNotFoundError(
            f"No Lending Club CSV found under {data_dir}. "
            "Expected something like 'accepted_2007_to_2018Q4.csv'."
        )
    return candidates[0]


def load_lending_club(
    data_dir: Path = DATA_RAW,
    nrows: int | None = 150_000,
    train_cutoff_year: int | None = None,
) -> Tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, str],
    np.ndarray, np.ndarray, np.ndarray,
    np.ndarray | None, np.ndarray | None, np.ndarray | None,
]:
    """
    Load Lending Club (accepted_2007_to_2018Q4.csv). Temporal split by issue_d.
    train_cutoff_year: e.g. 2014 → train up to 2014, val 2015–2016, future 2017–2018.
    Target: target_default (1=Charged Off, 0=Fully Paid).
    """
    csv_path = _find_lending_club_csv(Path(data_dir))
    df = pd.read_csv(csv_path, usecols=LENDING_CLUB_COLUMNS, low_memory=False)
    mask = df["loan_status"].isin([LENDING_CLUB_DEFAULT_STATUS, LENDING_CLUB_PAID_STATUS])
    df = df.loc[mask].copy()
    df["target_default"] = (df["loan_status"] == LENDING_CLUB_DEFAULT_STATUS).astype(int)
    df["issue_d"] = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
    df = df.dropna(subset=["issue_d"])
    df = df.loc[(df["issue_d"].dt.year >= 2008) & (df["issue_d"].dt.year <= 2018)]
    (
        train_df, val_df, future_df, year_ranges,
        train_years, val_years, future_years,
        train_months, val_months, future_months,
    ) = create_temporal_split(df, time_column="issue_d", train_cutoff_year=train_cutoff_year)
    if nrows is not None and (len(train_df) + len(val_df) + len(future_df)) > nrows:
        total = len(train_df) + len(val_df) + len(future_df)
        n_train = max(1, int(nrows * len(train_df) / total))
        n_val = max(1, int(nrows * len(val_df) / total))
        n_future = max(1, nrows - n_train - n_val)
        rng = np.random.default_rng(42)
        t_idx = rng.choice(len(train_df), size=min(n_train, len(train_df)), replace=False)
        v_idx = rng.choice(len(val_df), size=min(n_val, len(val_df)), replace=False)
        f_idx = rng.choice(len(future_df), size=min(n_future, len(future_df)), replace=False)
        train_df = train_df.iloc[t_idx].reset_index(drop=True)
        val_df = val_df.iloc[v_idx].reset_index(drop=True)
        future_df = future_df.iloc[f_idx].reset_index(drop=True)
        train_years = train_years[t_idx]
        val_years = val_years[v_idx]
        future_years = future_years[f_idx]
        if train_months is not None:
            train_months = train_months[t_idx]
            val_months = val_months[v_idx]
            future_months = future_months[f_idx]
    return (
        train_df, val_df, future_df, year_ranges,
        train_years, val_years, future_years,
        train_months, val_months, future_months,
    )


def get_dataset_load_fn(dataset_name: str):
    """Return (load_fn, target_col) for the given dataset key."""
    if dataset_name == DATASET_GIVE_ME_CREDIT:
        return load_give_me_some_credit, "SeriousDlqin2yrs"
    if dataset_name == DATASET_HOME_CREDIT:
        return load_home_credit, "TARGET"
    if dataset_name == DATASET_GERMAN:
        return load_german_credit, "TARGET"
    if dataset_name == DATASET_LENDING_CLUB:
        return load_lending_club, "target_default"
    raise ValueError(f"Unknown dataset: {dataset_name}")


def get_dataset_year_range(dataset_name: str, data_dir: Path | None = None) -> tuple[int, int]:
    """
    Return (min_year, max_year) for the dataset without full load.
    Used by the dashboard to set training cutoff slider range (min_year+5 to max_year-4).
    """
    data_dir = data_dir or DATA_RAW
    if dataset_name == DATASET_LENDING_CLUB:
        try:
            csv_path = _find_lending_club_csv(Path(data_dir))
            df = pd.read_csv(csv_path, usecols=["issue_d"], nrows=50000)
            df["issue_d"] = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
            df = df.dropna()
            return get_year_range(df, "issue_d")
        except Exception:
            return (DEFAULT_MIN_YEAR, DEFAULT_MAX_YEAR)
    return (DEFAULT_MIN_YEAR, DEFAULT_MAX_YEAR)
