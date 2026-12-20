
from pathlib import Path

import joblib
import pandas as pd

from src.genai.data_loader import load_graph_transactions

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "Model" / "xgboost_graph_enhanced.joblib"

_model = None


def load_model():
    global _model

    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Graph-enhanced model not found: {MODEL_PATH}"
            )

        _model = joblib.load(MODEL_PATH)

    return _model


def predict_transaction(transaction_id: str) -> dict:
    if not transaction_id or not transaction_id.strip():
        raise ValueError("Transaction ID cannot be empty.")

    df = load_graph_transactions()

    matches = df[
        df["transaction_id"].astype(str) == transaction_id.strip()
    ]

    if matches.empty:
        raise ValueError("Transaction not found.")

    row = matches.iloc[[0]].copy()

    # Generate timestamp features exactly as in training.
    if "timestamp" in row.columns:
        timestamp = pd.to_datetime(
            row["timestamp"], errors="coerce", dayfirst=True
        )

        row["event_hour"] = timestamp.dt.hour
        row["event_dayofweek"] = timestamp.dt.dayofweek
        row["event_month"] = timestamp.dt.month
        row["event_day"] = timestamp.dt.day

    model = load_model()

    # Use the exact input columns recorded by the trained pipeline.
    if not hasattr(model, "feature_names_in_"):
        raise RuntimeError(
            "Model does not expose feature_names_in_. "
            "Check the saved model and training pipeline."
        )

    expected_features = list(model.feature_names_in_)

    missing = [
        col for col in expected_features if col not in row.columns
    ]

    if missing:
        raise ValueError(
            f"Missing model features: {missing}"
        )

    X = row[expected_features]

    prediction = int(model.predict(X)[0])
    probability = float(model.predict_proba(X)[0][1])

    return {
        "transaction_id": transaction_id,
        "prediction": (
            "Suspicious" if prediction == 1 else "Normal"
        ),
        "suspicious_probability": round(probability * 100, 2),
        "model": "Graph-Enhanced XGBoost",
        "label_note": (
            "Prediction of the dataset's synthetic is_suspicious "
            "label; not independently verified fraud."
        )
    }
