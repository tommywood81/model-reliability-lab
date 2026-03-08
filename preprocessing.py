from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES: List[str] = [
    "loan_amnt",
    "annual_inc",
    "dti",
    "fico_range_low",
    "fico_range_high",
    "installment",
    "revol_util",
]

CAT_FEATURES: List[str] = [
    "emp_length",
    "home_ownership",
    "term",
]

TARGET_COLUMN = "target_default"


@dataclass
class PreprocessingArtifacts:
    """Container for fitted preprocessing objects and metadata."""

    preprocessor: ColumnTransformer
    feature_names: np.ndarray
    numeric_indices: np.ndarray


def build_preprocessor(
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Create a ColumnTransformer for numeric and categorical features."""
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(steps=numeric_steps)

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CAT_FEATURES),
        ]
    )
    return preprocessor


def fit_preprocessor(
    train_df: pd.DataFrame,
    scale_numeric: bool = True,
) -> PreprocessingArtifacts:
    """Fit preprocessing on training data only and return artifacts."""
    preprocessor = build_preprocessor(scale_numeric=scale_numeric)
    X_train = train_df[NUMERIC_FEATURES + CAT_FEATURES]
    preprocessor.fit(X_train)

    # Feature names and indices for numeric block
    try:
        feature_names = preprocessor.get_feature_names_out()
    except AttributeError:
        feature_names = np.array(
            [f"f_{i}" for i in range(preprocessor.transform(X_train).shape[1])]
        )

    numeric_indices = np.arange(len(NUMERIC_FEATURES))

    return PreprocessingArtifacts(
        preprocessor=preprocessor,
        feature_names=feature_names,
        numeric_indices=numeric_indices,
    )


def transform_split(
    artifacts: PreprocessingArtifacts,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    future_df: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Transform temporal splits using a fitted preprocessor.

    Returns
    -------
    X_train, y_train, X_val, y_val, X_future, y_future
    """
    pp = artifacts.preprocessor

    def _xy(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        X = df[NUMERIC_FEATURES + CAT_FEATURES]
        y = df[TARGET_COLUMN].to_numpy(dtype=np.float32)
        X_t = pp.transform(X)
        return X_t.astype(np.float32), y

    X_train, y_train = _xy(train_df)
    X_val, y_val = _xy(val_df)
    X_future, y_future = _xy(future_df)

    return X_train, y_train, X_val, y_val, X_future, y_future


def train_val_future_matrices(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    future_df: pd.DataFrame,
    *,
    scale_numeric: bool = True,
) -> Tuple[PreprocessingArtifacts, Dict[str, np.ndarray]]:
    """Fit preprocessing and return transformed matrices for all splits."""
    artifacts = fit_preprocessor(train_df, scale_numeric=scale_numeric)
    (
        X_train,
        y_train,
        X_val,
        y_val,
        X_future,
        y_future,
    ) = transform_split(artifacts, train_df, val_df, future_df)

    arrays: Dict[str, np.ndarray] = {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_future": X_future,
        "y_future": y_future,
    }
    return artifacts, arrays

