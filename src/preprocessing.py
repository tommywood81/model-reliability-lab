"""
Preprocessing pipelines for each dataset. Uses sklearn Pipelines.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_numeric_categorical_preprocessor(
    numeric_features: List[str],
    categorical_features: List[str],
    scale: bool = True,
) -> ColumnTransformer:
    """Build a ColumnTransformer: impute + optional scale for numeric, impute + OHE for categorical."""
    transformers = []
    if numeric_features:
        numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale:
            numeric_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(numeric_steps), numeric_features))
    if categorical_features:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("cat", cat_pipe, categorical_features))
    return ColumnTransformer(transformers)


# Give Me Some Credit: all numeric except target
GIVE_ME_NUMERIC = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]
GIVE_ME_CAT: List[str] = []


# Home Credit: mix of numeric and categorical (FLAG_* are Y/N in raw data)
HOME_CREDIT_NUMERIC = [
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
    "DAYS_BIRTH",
    "DAYS_EMPLOYED",
    "CNT_CHILDREN",
]
HOME_CREDIT_CAT = [
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "FLAG_OWN_CAR",
    "FLAG_OWN_REALTY",
]


# Lending Club: numeric + categorical (emp_length, home_ownership, term)
LENDING_CLUB_NUMERIC = [
    "loan_amnt",
    "annual_inc",
    "dti",
    "installment",
    "fico_range_low",
    "fico_range_high",
    "revol_util",
]
LENDING_CLUB_CAT = ["emp_length", "home_ownership", "term"]


# German: all features are string/categorical codes in german.data
GERMAN_NUMERIC: List[str] = []
GERMAN_CAT = [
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
]


def get_preprocessor_config(dataset_name: str) -> Tuple[List[str], List[str]]:
    """Return (numeric_cols, categorical_cols) for the dataset."""
    from src.config import (
        DATASET_GERMAN,
        DATASET_GIVE_ME_CREDIT,
        DATASET_HOME_CREDIT,
        DATASET_LENDING_CLUB,
    )
    if dataset_name == DATASET_GIVE_ME_CREDIT:
        return GIVE_ME_NUMERIC, GIVE_ME_CAT
    if dataset_name == DATASET_HOME_CREDIT:
        return HOME_CREDIT_NUMERIC, HOME_CREDIT_CAT
    if dataset_name == DATASET_GERMAN:
        return GERMAN_NUMERIC, GERMAN_CAT
    if dataset_name == DATASET_LENDING_CLUB:
        return LENDING_CLUB_NUMERIC, LENDING_CLUB_CAT
    raise ValueError(f"Unknown dataset: {dataset_name}")


def get_feature_columns(dataset_name: str) -> List[str]:
    """Return ordered list of feature column names (numeric then categorical)."""
    num, cat = get_preprocessor_config(dataset_name)
    return num + cat


def fit_transform_splits(
    preprocessor: ColumnTransformer,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    future_df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Fit preprocessor on train, transform train/val/future.
    Returns (X_train, y_train, X_val, y_val, X_future, y_future) as numpy arrays.
    """
    X_train = train_df[feature_cols]
    X_val = val_df[feature_cols]
    X_future = future_df[feature_cols]
    y_train = train_df[target_col].values
    y_val = val_df[target_col].values
    y_future = future_df[target_col].values

    preprocessor.fit(X_train)
    X_train_t = preprocessor.transform(X_train)
    X_val_t = preprocessor.transform(X_val)
    X_future_t = preprocessor.transform(X_future)

    return (
        X_train_t.astype(np.float32),
        y_train.astype(np.int32),
        X_val_t.astype(np.float32),
        y_val.astype(np.int32),
        X_future_t.astype(np.float32),
        y_future.astype(np.int32),
    )
