from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


RANDOM_SEED = 42


REQUIRED_COLUMNS = [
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


STATUS_DEFAULT = "Charged Off"
STATUS_NON_DEFAULT = "Fully Paid"


def _find_default_csv(raw_dir: Path) -> Path:
    """Return the default Lending Club CSV path, raising if not found."""
    candidates = sorted(raw_dir.glob("accepted_2007_to_2018Q4*.csv"))
    if not candidates:
        raise FileNotFoundError(
            f"No Lending Club CSV found under {raw_dir}. "
            "Expected something like 'accepted_2007_to_2018Q4.csv'."
        )
    return candidates[0]


def load_lending_club_data(
    raw_dir: str | Path = "data/raw",
    n_samples: int | None = 200_000,
) -> pd.DataFrame:
    """Load and lightly clean Lending Club data.

    Parameters
    ----------
    raw_dir:
        Directory containing the accepted loans CSV.
    n_samples:
        Optional upper bound on rows to load for faster local experimentation.
        Sampling is performed after basic filtering and sorting to preserve
        the temporal structure as much as possible.
    """
    raw_path = Path(raw_dir)
    csv_path = _find_default_csv(raw_path)

    usecols = REQUIRED_COLUMNS.copy()
    df = pd.read_csv(csv_path, usecols=usecols, low_memory=False)

    # Target definition and status filtering
    mask_valid_status = df["loan_status"].isin([STATUS_DEFAULT, STATUS_NON_DEFAULT])
    df = df.loc[mask_valid_status].copy()

    df["target_default"] = (df["loan_status"] == STATUS_DEFAULT).astype(int)

    # Basic cleaning and typing
    df["issue_d"] = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
    df = df.dropna(subset=["issue_d"])

    # Keep only the required columns plus the target
    df = df[REQUIRED_COLUMNS + ["target_default"]]

    # Sort chronologically to make temporal splits straightforward
    df = df.sort_values("issue_d").reset_index(drop=True)

    if n_samples is not None and len(df) > n_samples:
        # Sample a contiguous temporal window for performance while preserving order.
        rng = np.random.default_rng(RANDOM_SEED)
        start_idx = int(rng.integers(0, len(df) - n_samples))
        df = df.iloc[start_idx : start_idx + n_samples].reset_index(drop=True)

    return df


def temporal_split(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataset into train, validation, and future stress windows.

    - Train: 2008–2014
    - Validation: 2015–2016
    - Future: 2017–2018
    """
    years = df["issue_d"].dt.year

    train_mask = (years >= 2008) & (years <= 2014)
    val_mask = (years >= 2015) & (years <= 2016)
    future_mask = (years >= 2017) & (years <= 2018)

    train_df = df.loc[train_mask].reset_index(drop=True)
    val_df = df.loc[val_mask].reset_index(drop=True)
    future_df = df.loc[future_mask].reset_index(drop=True)

    if train_df.empty or val_df.empty or future_df.empty:
        raise ValueError(
            "One or more temporal splits are empty. "
            "Check that the input data covers 2008–2018 and that issue_d is parsed correctly."
        )

    return train_df, val_df, future_df

