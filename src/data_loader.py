"""
Load and split datasets for the ML Monitoring Dashboard.
Uses forward chronological splits: Training (all except final 4 years),
Validation OOS (next 2 years), Future Holdout (final 2 years).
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
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """
    Split DataFrame into train, validation_oos, future_oos by forward chronology.
    Rule: all years except final 4 → train, next 2 years → validation, final 2 → future.

    If time_column is provided, extract year and apply rule.
    If not, create synthetic time index and pseudo-years (divide into 10 periods: 6/2/2).

    Returns (train_df, val_df, future_df, year_ranges) where year_ranges maps split names
    to display strings like "2010–2014" or "Period 1–6".
    """
    df = df.copy()

    if time_column is not None and time_column in df.columns:
        # Real time column: extract year
        ser = df[time_column]
        if pd.api.types.is_datetime64_any_dtype(ser):
            years = ser.dt.year
        else:
            years = pd.to_datetime(ser, errors="coerce").dt.year
        years = years.dropna().astype(int)
        df["_year"] = years
        df = df.dropna(subset=["_year"]).sort_values("_year").reset_index(drop=True)
        unique_years = sorted(df["_year"].unique())
        if len(unique_years) < 6:
            raise ValueError(
                f"Need at least 6 distinct years for temporal split, got {len(unique_years)}"
            )
        max_year = unique_years[-1]
        train_years = [y for y in unique_years if y <= max_year - 4]
        val_years = [y for y in unique_years if max_year - 3 <= y <= max_year - 2]
        future_years = [y for y in unique_years if y >= max_year - 1]
        train_df = df[df["_year"].isin(train_years)].copy()
        val_df = df[df["_year"].isin(val_years)].copy()
        future_df = df[df["_year"].isin(future_years)].copy()
        year_ranges = {
            SPLIT_TRAIN: f"{min(train_years)}–{max(train_years)}" if train_years else "—",
            SPLIT_VALIDATION_OOS: f"{min(val_years)}–{max(val_years)}" if val_years else "—",
            SPLIT_FUTURE_OOS: f"{min(future_years)}–{max(future_years)}" if future_years else "—",
        }
    else:
        # Synthetic time: divide into pseudo-years
        n = len(df)
        df["synthetic_time"] = np.arange(n)
        rows_per_year = max(1, n // SYNTHETIC_TOTAL_YEARS)
        df["_year"] = (df["synthetic_time"] // rows_per_year).clip(
            upper=SYNTHETIC_TOTAL_YEARS - 1
        )
        df = df.drop(columns=["synthetic_time"])
        train_df = df[df["_year"] < SYNTHETIC_TRAIN_YEARS].copy()
        val_df = df[
            (df["_year"] >= SYNTHETIC_TRAIN_YEARS)
            & (df["_year"] < SYNTHETIC_TRAIN_YEARS + SYNTHETIC_VAL_YEARS)
        ].copy()
        future_df = df[df["_year"] >= SYNTHETIC_TRAIN_YEARS + SYNTHETIC_VAL_YEARS].copy()
        year_ranges = {
            SPLIT_TRAIN: "Period 1–6",
            SPLIT_VALIDATION_OOS: "Period 7–8",
            SPLIT_FUTURE_OOS: "Period 9–10",
        }

    for d in (train_df, val_df, future_df):
        d.drop(columns=["_year"], errors="ignore", inplace=True)

    train_df["dataset_split"] = SPLIT_TRAIN
    val_df["dataset_split"] = SPLIT_VALIDATION_OOS
    future_df["dataset_split"] = SPLIT_FUTURE_OOS

    if train_df.empty or val_df.empty or future_df.empty:
        raise ValueError(
            "Temporal splits produced empty sets. Need sufficient data for train/validation/future."
        )

    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), future_df.reset_index(drop=True), year_ranges


def load_give_me_some_credit(
    data_dir: Path = DATA_RAW,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """
    Load Give Me Some Credit (cs-training.csv).
    Target: SeriousDlqin2yrs (1=default, 0=repaid).
    Uses synthetic temporal split (no year column).
    """
    path = data_dir / "cs-training.csv"
    if not path.exists():
        raise FileNotFoundError(f"Expected {path}")
    df = pd.read_csv(path, nrows=150_000)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    df = df.dropna(subset=["SeriousDlqin2yrs"])
    train_df, val_df, future_df, year_ranges = create_temporal_split(df, time_column=None)
    return train_df, val_df, future_df, year_ranges


def load_home_credit(
    data_dir: Path = DATA_RAW,
    nrows: int | None = 50_000,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """
    Load Home Credit Default Risk (application_train.csv).
    Target: TARGET (1=default, 0=repaid).
    Uses synthetic temporal split (no year column).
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
    train_df, val_df, future_df, year_ranges = create_temporal_split(df, time_column=None)
    return train_df, val_df, future_df, year_ranges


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
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """
    Load German Credit (german.data).
    Target: class (1=good, 2=bad). We encode as default=1 when class==2, else 0.
    Uses synthetic temporal split (no year column).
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
    train_df, val_df, future_df, year_ranges = create_temporal_split(df, time_column=None)
    return train_df, val_df, future_df, year_ranges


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
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """
    Load Lending Club (accepted_2007_to_2018Q4.csv). Temporal split by issue_d:
    Train (all except final 4 years), Validation 2015–2016, Future 2017–2018.
    Target: target_default (1=Charged Off, 0=Fully Paid).
    Reads full CSV so all periods are present, then subsamples to nrows if set.
    """
    csv_path = _find_lending_club_csv(Path(data_dir))
    df = pd.read_csv(csv_path, usecols=LENDING_CLUB_COLUMNS, low_memory=False)
    mask = df["loan_status"].isin([LENDING_CLUB_DEFAULT_STATUS, LENDING_CLUB_PAID_STATUS])
    df = df.loc[mask].copy()
    df["target_default"] = (df["loan_status"] == LENDING_CLUB_DEFAULT_STATUS).astype(int)
    df["issue_d"] = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
    df = df.dropna(subset=["issue_d"])
    df = df.loc[(df["issue_d"].dt.year >= 2008) & (df["issue_d"].dt.year <= 2018)]
    train_df, val_df, future_df, year_ranges = create_temporal_split(df, time_column="issue_d")
    if nrows is not None and (len(train_df) + len(val_df) + len(future_df)) > nrows:
        total = len(train_df) + len(val_df) + len(future_df)
        n_train = max(1, int(nrows * len(train_df) / total))
        n_val = max(1, int(nrows * len(val_df) / total))
        n_future = max(1, nrows - n_train - n_val)
        train_df = train_df.sample(n=min(n_train, len(train_df)), random_state=42).reset_index(drop=True)
        val_df = val_df.sample(n=min(n_val, len(val_df)), random_state=43).reset_index(drop=True)
        future_df = future_df.sample(n=min(n_future, len(future_df)), random_state=44).reset_index(drop=True)
    return train_df, val_df, future_df, year_ranges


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
