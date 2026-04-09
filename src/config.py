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

# PSI thresholds (industry standard: 0.1 moderate, 0.2 serious)
PSI_STABLE = 0.1
PSI_MODERATE = 0.2

# Dataset keys
DATASET_GIVE_ME_CREDIT = "Give Me Some Credit"
DATASET_HOME_CREDIT = "Home Credit Default Risk"
DATASET_GERMAN = "German Credit"
DATASET_LENDING_CLUB = "Lending Club"

# Scenario presets: (noise_pct, downturn_pct, speed)
SCENARIO_NORMAL = ("Normal conditions", 0.0, 0.0, "Gradual")
SCENARIO_MILD_DOWNTURN = ("Mild economic downturn", 0.04, 0.02, "Gradual")
SCENARIO_CREDIT_CRISIS = ("Credit crisis", 0.10, 0.06, "Sudden")
SCENARIO_SEVERE_SHIFT = ("Severe distribution shift", 0.20, 0.08, "Shock")
SCENARIOS = [SCENARIO_NORMAL, SCENARIO_MILD_DOWNTURN, SCENARIO_CREDIT_CRISIS, SCENARIO_SEVERE_SHIFT]
