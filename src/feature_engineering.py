"""
Feature engineering hooks. Currently delegates to preprocessing; extend for dataset-specific features.
"""
from __future__ import annotations

import pandas as pd

from src.preprocessing import get_feature_columns, get_preprocessor_config


def get_features_for_dataset(dataset_name: str) -> list:
    """Return list of feature column names for the dataset."""
    return get_feature_columns(dataset_name)
