# UPI Sentinel AI – Upgrade Track

This folder preserves the original UPI fraud detection application and adds a staged ML upgrade.

## Dataset and label caveat

The original `Dataset/upi_transaction.csv` has 10,000 rows and an `is_suspicious` column with 500 positive rows. The existing project describes the dataset as synthetic and without confirmed fraud labels. Therefore, Phase 1 models predict the **synthetic suspicious indicator**, not independently verified real-world fraud.

The training pipeline deliberately excludes:
- `is_suspicious` from input features (it is the target)
- `risk_score`, `risk_level`, and `anomaly_pattern`
- existing anomaly detector outputs such as `iqr_outlier`, `is_anomaly`, and `time_anomaly`
- direct transaction/account/device identifiers
- post-event fields `txn_status` and `failure_reason`

The model uses a chronological 80/20 split to reduce future-to-past leakage. Metrics are for this synthetic proxy task only.

## Phase 1 – Setup

From the project root in PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r Requirement.txt
python -m pip install -r requirements-advanced.txt
```

If you already have a working virtual environment, activate it and install only `requirements-advanced.txt`.

## Step 1 – Audit the dataset

```powershell
python -m src.data.audit_dataset
```

Creates `reports/dataset_audit.json`.

## Step 2 – Train baseline supervised models

```powershell
python -m src.detection.train_supervised
```

Creates:
- `Model/xgboost_proxy_label.joblib`
- `Model/lightgbm_proxy_label.joblib`
- `reports/supervised_baseline_metrics.json`

The default classification threshold is 0.5. We will later tune thresholds based on precision-recall tradeoffs and the cost of false positives/false negatives.

## Existing application

The original FastAPI, Streamlit, Gemini/Ollama, Isolation Forest model, notebook and datasets are retained. The new models are not wired into the old UI yet; integration comes after the baseline is tested.

## Security

The original uploaded archive contained `Backend/.env`. This upgrade copy intentionally excludes that file. If its Gemini key was real, rotate/revoke it and create a fresh local `Backend/.env` from `.env.example`. Never commit or upload the real `.env`.
