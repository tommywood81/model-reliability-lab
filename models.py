from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


RANDOM_SEED = 42


class ProbModel(Protocol):
    """Protocol for probability models used in the dashboard."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ProbModel":  # pragma: no cover - protocol
        ...

    def predict_proba(self, X: np.ndarray) -> np.ndarray:  # pragma: no cover - protocol
        ...


@dataclass
class LogisticModel:
    """Wrapper around scikit-learn LogisticRegression."""

    C: float = 1.0
    max_iter: int = 500

    def __post_init__(self) -> None:
        self._model = LogisticRegression(
            C=self.C,
            max_iter=self.max_iter,
            n_jobs=-1,
            random_state=RANDOM_SEED,
            solver="lbfgs",
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticModel":
        self._model.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict_proba(X)[:, 1]


@dataclass
class XGBoostModel:
    """Wrapper around XGBoost classifier with fixed hyperparameters."""

    max_depth: int = 4
    n_estimators: int = 300
    learning_rate: float = 0.05

    def __post_init__(self) -> None:
        self._model = XGBClassifier(
            max_depth=self.max_depth,
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "XGBoostModel":
        self._model.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        proba = self._model.predict_proba(X)
        return proba[:, 1]


class MLPNet(nn.Module):
    """Simple MLP for binary classification."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return self.net(x)


@dataclass
class MLPModel:
    """PyTorch MLP trained with BCE loss."""

    n_epochs: int = 12
    batch_size: int = 2048
    lr: float = 1e-3
    device: str | None = None

    def __post_init__(self) -> None:
        torch.manual_seed(RANDOM_SEED)
        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._net: MLPNet | None = None

    def _build_net(self, input_dim: int) -> None:
        self._net = MLPNet(input_dim).to(self.device)  # type: ignore[arg-type]

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MLPModel":
        X_t = torch.from_numpy(X.astype(np.float32))
        y_t = torch.from_numpy(y.astype(np.float32)).unsqueeze(1)

        if self._net is None:
            self._build_net(X_t.shape[1])

        assert self._net is not None
        net = self._net
        net.train()

        dataset = TensorDataset(X_t, y_t)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        optimizer = torch.optim.Adam(net.parameters(), lr=self.lr)
        criterion = nn.BCELoss()

        for _ in range(self.n_epochs):
            for batch_X, batch_y in loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)

                optimizer.zero_grad()
                outputs = net(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._net is None:
            raise RuntimeError("MLPModel has not been fitted yet.")

        self._net.eval()
        with torch.no_grad():
            X_t = torch.from_numpy(X.astype(np.float32)).to(self.device)
            outputs = self._net(X_t).squeeze(1).cpu().numpy()
        return outputs

