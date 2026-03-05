Model Reliability Lab
======================

An interactive Streamlit dashboard for stress‑testing credit risk models under temporal and synthetic distribution shift using Lending Club accepted loans data.

Purpose
-------

The goal of this project is to demonstrate how model performance and calibration degrade under:

- **Forward validation** across time (2008–2014 train → 2015–2016 validation → 2017–2018 future stress).
- **Feature noise** applied to evaluation data to simulate data quality / measurement issues.
- **Default rate shifts** to mimic macroeconomic downturns and label distribution changes.

Dataset
-------

This project uses the public **Lending Club accepted loans** dataset (2007–2018). The data file is expected at:

- `data/raw/accepted_2007_to_2018Q4.csv`

Key fields:

- `issue_d` (converted to datetime, used for temporal split)
- `loan_amnt`
- `annual_inc`
- `dti`
- `emp_length`
- `fico_range_low`
- `fico_range_high`
- `installment`
- `revol_util`
- `home_ownership`
- `term`
- `loan_status`

Target definition:

- Binary default flag where:
  - `1` = **Charged Off**
  - `0` = **Fully Paid**
- All other `loan_status` values are dropped.

Temporal Split
--------------

- **Train**: 2008–2014 issues
- **Validation**: 2015–2016 issues
- **Future Stress Window**: 2017–2018 issues

All preprocessing (imputation, encoding, scaling) is fit on the training period only and applied to later periods to avoid temporal leakage.

Models
------

The dashboard compares three model classes:

- **Logistic Regression** (linear baseline on standardised features)
- **XGBoost** gradient boosted trees with:
  - `max_depth = 4`
  - `n_estimators = 300`
  - `learning_rate = 0.05`
- **PyTorch MLP**:
  - Hidden layers: 128 → ReLU → 64 → ReLU
  - Output: single sigmoid unit
  - Loss: binary cross‑entropy
  - Optimiser: Adam
  - Training: 10–15 epochs on preprocessed features

All models return **predicted default probabilities** for downstream risk metrics and calibration.

Stress Scenarios
----------------

Stress controls are applied **only to evaluation splits** (validation or future), never to the training data:

1. **Time Selector**
   - Choose between:
     - Validation (2015–2016)
     - Future (2017–2018)

2. **Feature Noise**
   - Slider from **0% to 30%**.
   - Adds Gaussian noise to **numeric features after preprocessing**:
     - `X_stress = X + noise_level * std(feature) * N(0, 1)`

3. **Default Rate Shift**
   - Slider from **0% to +5%**.
   - Simulates macro downturn by shifting predicted probabilities:
     - `p_new = clip(p + shift_value, 0, 1)`.

Metrics and Visualisation
-------------------------

For each model and stress configuration, the dashboard reports:

- **ROC AUC**
- **PR AUC**
- **Brier Score**
- **Expected Loss**:
  - Assumes loss given default = 1, non‑default = 0
  - \( \text{Expected Loss} = \text{mean}(\hat{p}) \)
- **Actual Default Rate**

Plots (matplotlib):

- ROC curve
- 10‑bin reliability (calibration) diagram

As feature noise and default rate shift increase, both the metrics and plots show how:

- Discrimination decreases (AUCs fall).
- Calibration worsens (curves deviate from the diagonal).
- Expected loss and apparent risk drift.

Running the Project
-------------------

1. Create and activate a virtual environment (example using PowerShell):

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Ensure the Lending Club CSV is available at `data/raw/accepted_2007_to_2018Q4.csv`.

4. Launch the Streamlit app from the project root:

   ```bash
   streamlit run app.py
   ```

Project Structure
-----------------

- `app.py` – Streamlit dashboard entry point.
- `data_loader.py` – Data loading, filtering, and temporal split helpers.
- `preprocessing.py` – Feature engineering and scikit‑learn preprocessing pipelines.
- `models.py` – Logistic Regression, XGBoost, and PyTorch MLP model wrappers.
- `stress.py` – Feature noise and default rate shift transformations.
- `metrics.py` – Metric computation and plotting utilities.
- `requirements.txt` – Python dependency specifications.
- `README.md` – Project documentation.

Key Insight
-----------

This lab highlights that:

- Models often **age poorly** under temporal drift.
- Different model classes exhibit **different degradation slopes** under noise and label shift.
- Good **calibration and risk metrics** are critical for understanding business impact beyond headline AUC.

# model-reliability-lab