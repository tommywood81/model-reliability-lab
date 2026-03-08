"""
Train and expose Logistic Regression, MLP, and XGBoost with fixed hyperparameters.
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

from src.config import RANDOM_SEED


def get_logistic_regression() -> LogisticRegression:
    """Logistic Regression: lbfgs, L2, max_iter=1000."""
    return LogisticRegression(
        solver="lbfgs",
        max_iter=1000,
        penalty="l2",
        random_state=RANDOM_SEED,
    )


def get_mlp_classifier(input_dim: int | None = None) -> MLPClassifier:
    """MLP: hidden (64,32), relu, alpha=0.0005, max_iter=300."""
    return MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        alpha=0.0005,
        max_iter=300,
        random_state=RANDOM_SEED,
    )


def get_xgboost_classifier() -> XGBClassifier:
    """XGBoost: n_estimators=300, max_depth=5, lr=0.05, subsample=0.8, colsample_bytree=0.8."""
    return XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_SEED,
        eval_metric="logloss",
    )


def train_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> Dict[str, Any]:
    """
    Train Logistic Regression, MLP, and XGBoost. Return dict of fitted estimators.
    """
    models = {
        "Logistic Regression": get_logistic_regression(),
        "MLP": get_mlp_classifier(),
        "XGBoost": get_xgboost_classifier(),
    }
    for name, clf in models.items():
        clf.fit(X_train, y_train)
    return models
