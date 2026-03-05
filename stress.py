from __future__ import annotations

import numpy as np


def apply_feature_noise(
    X: np.ndarray,
    numeric_indices: np.ndarray,
    noise_level: float,
) -> np.ndarray:
    """Apply Gaussian noise to numeric features after preprocessing.

    Parameters
    ----------
    X:
        Preprocessed feature matrix.
    numeric_indices:
        Indices of numeric feature columns within X.
    noise_level:
        Scalar in [0, 0.3] representing 0–30% noise level.
    """
    if noise_level <= 0.0:
        return X

    X_noisy = X.copy()
    numeric_block = X_noisy[:, numeric_indices]
    std = numeric_block.std(axis=0, ddof=0)
    std[std == 0.0] = 1.0

    noise = noise_level * std * np.random.normal(size=numeric_block.shape)
    X_noisy[:, numeric_indices] = numeric_block + noise
    return X_noisy


def apply_default_rate_shift(
    proba: np.ndarray,
    shift: float,
) -> np.ndarray:
    """Shift predicted default probabilities upward to simulate downturn."""
    if shift <= 0.0:
        return proba
    return np.clip(proba + shift, 0.0, 1.0)

