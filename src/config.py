"""
Configuration constants and paths for the ML Monitoring Dashboard.
"""
from __future__ import annotations

from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"

# Reproducibility
RANDOM_SEED = 42

# Temporal split (simulated by row order)
TRAIN_FRAC = 0.6
VAL_FRAC = 0.2
FUTURE_FRAC = 0.2

# Rolling monitoring
DEFAULT_ROLLING_WINDOW = 500

# Drift thresholds (Brier score)
BRIER_P95_INVESTIGATE = 0.95  # 95th percentile of val Brier → investigate
BRIER_P99_RETRAIN = 0.99      # 99th percentile → retrain recommended

# PSI thresholds
PSI_STABLE = 0.1
PSI_MODERATE = 0.25

# Dataset keys
DATASET_GIVE_ME_CREDIT = "Give Me Some Credit"
DATASET_HOME_CREDIT = "Home Credit Default Risk"
DATASET_GERMAN = "German Credit"
DATASET_LENDING_CLUB = "Lending Club"
