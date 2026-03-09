"""
Utilities for dataset year range and model lifecycle time windows.
Used by the dashboard to display real years and compute train/validation/future splits.
"""
from __future__ import annotations

from typing import Any

import pandas as pd


# Default year range when dataset has no time column (for display and synthetic mapping)
DEFAULT_MIN_YEAR = 2004
DEFAULT_MAX_YEAR = 2019


def get_year_range(df: pd.DataFrame, time_column: str | None = None) -> tuple[int, int]:
    """
    Extract the time range from the dataset.

    When time_column is present and valid, returns (min_year, max_year) from that column.
    When no time column exists (e.g. Give Me Some Credit), returns a default range
    so the UI can display years and map synthetic periods to years.

    Returns:
        (min_year, max_year), e.g. (2004, 2019).
    """
    if time_column is not None and time_column in df.columns:
        ser = df[time_column]
        if pd.api.types.is_datetime64_any_dtype(ser):
            years = ser.dt.year
        else:
            years = pd.to_datetime(ser, errors="coerce").dt.year
        years = years.dropna()
        if len(years) == 0:
            return (DEFAULT_MIN_YEAR, DEFAULT_MAX_YEAR)
        return (int(years.min()), int(years.max()))
    return (DEFAULT_MIN_YEAR, DEFAULT_MAX_YEAR)


def compute_time_splits(
    min_year: int,
    max_year: int,
    training_cutoff: int,
) -> dict[str, Any]:
    """
    Compute model lifecycle time windows from dataset range and training cutoff.

    Rules:
      - Training: min_year → training_cutoff
      - Validation (OOS): training_cutoff+1 → training_cutoff+2
      - Future Holdout (OOS): training_cutoff+3 → training_cutoff+4

    Returns:
        Dict with keys:
          - "training": "min_year–cutoff" (e.g. "2004–2015")
          - "validation": "cutoff+1–cutoff+2" (e.g. "2016–2017")
          - "future_holdout": "cutoff+3–cutoff+4" (e.g. "2018–2019")
          - "training_start", "training_end", "validation_start", "validation_end",
            "future_start", "future_end" (int) for chart bounds and controls
    """
    val_start = training_cutoff + 1
    val_end = training_cutoff + 2
    future_start = training_cutoff + 3
    future_end = training_cutoff + 4
    return {
        "training": f"{min_year}–{training_cutoff}",
        "validation": f"{val_start}–{val_end}",
        "future_holdout": f"{future_start}–{future_end}",
        "training_start": min_year,
        "training_end": training_cutoff,
        "validation_start": val_start,
        "validation_end": val_end,
        "future_start": future_start,
        "future_end": future_end,
    }
