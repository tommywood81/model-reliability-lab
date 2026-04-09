# Stress Testing Credit Risk Models

Most ML projects stop at model training.  
This one focuses on the part teams actually deal with in production: **how a credit risk model drifts over time, when alerts should trigger, and when retraining is probably the right call**.

## What I Built

A lightweight Streamlit monitoring console that shows:

- 12-month out-of-sample calibration tracking (Brier Score)
- clear monitoring states: Stable, Monitoring Alert, Retraining Recommended
- prediction distribution shift vs training baseline
- feature drift view for debt-to-income style signals

The goal is simple: make model health easy to read in a few seconds.

## Why I Made It

I wanted this to feel closer to a real monitoring workflow than a typical notebook-only model demo.  
It is built to communicate risk clearly, not just report an AUC and move on.

## Stack

- Python
- Streamlit
- scikit-learn
- Plotly

## Quick Start

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run dashboard/app.py
```

## Repo Layout

- `dashboard/app.py` - main monitoring app
- `src/` - data loading, preprocessing, models, drift simulation, metrics
- `tests/` - pipeline tests
- `experiments/` - helper scripts and notes

## Notes

- Raw datasets and local caches are intentionally git-ignored.
- This repo is optimized for portfolio review and code walkthroughs.