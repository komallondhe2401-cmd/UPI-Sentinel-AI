
"""Train XGBoost with historical graph features."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "Dataset" / "upi_transaction_with_graph_features.csv"
MODEL_DIR = ROOT / "Model"
REPORT_DIR = ROOT / "reports"

TARGET = "is_suspicious"

GRAPH_FEATURES = [
    "sender_unique_receivers_before",
    "sender_txn_count_before",
    "sender_total_sent_before",
    "receiver_unique_senders_before",
    "receiver_txn_count_before",
    "receiver_total_received_before",
    "sender_receiver_txn_count_before",
]

IDENTIFIER_COLUMNS = {
    "transaction_id", "utr_number", "sender_id", "sender_vpa",
    "receiver_id", "receiver_vpa", "device_id",
}

LEAKAGE_COLUMNS = {
    TARGET, "risk_score", "risk_level", "anomaly_pattern",
    "final_risk_score", "final_risk_level", "iqr_outlier",
    "anomaly_prediction", "is_anomaly", "time_anomaly",
    "previous_device", "device_change",
}

POST_EVENT_COLUMNS = {"txn_status", "failure_reason"}


def load_and_prepare():

    df = pd.read_csv(DATA_PATH)

    if TARGET not in df.columns:
        raise ValueError("Target column is missing.")

    missing_features = [
        col for col in GRAPH_FEATURES if col not in df.columns
    ]

    if missing_features:
        raise ValueError(f"Missing graph features: {missing_features}")

    if df[TARGET].isna().any():
        raise ValueError("Target contains missing values.")

    y = df[TARGET].astype(int)

    if set(y.unique()) != {0, 1}:
        raise ValueError("Target must contain binary values 0 and 1.")

    ts = pd.to_datetime(
        df["timestamp"],
        dayfirst=True,
        errors="coerce"
    )

    if ts.isna().any():
        raise ValueError("Invalid timestamps detected.")

    df = df.copy()

    df["event_hour"] = ts.dt.hour
    df["event_dayofweek"] = ts.dt.dayofweek
    df["event_month"] = ts.dt.month
    df["event_day"] = ts.dt.day

    drop_cols = (
        IDENTIFIER_COLUMNS
        | LEAKAGE_COLUMNS
        | POST_EVENT_COLUMNS
        | {"timestamp"}
    )

    X = df.drop(
        columns=[c for c in drop_cols if c in df.columns]
    )

    X = X.dropna(axis=1, how="all")

    order = np.argsort(ts.to_numpy(), kind="stable")

    X = X.iloc[order].reset_index(drop=True)
    y = y.iloc[order].reset_index(drop=True)

    split_at = int(len(X) * 0.80)

    X_train = X.iloc[:split_at]
    X_test = X.iloc[split_at:]

    y_train = y.iloc[:split_at]
    y_test = y.iloc[split_at:]

    if y_train.nunique() < 2 or y_test.nunique() < 2:
        raise ValueError("Both partitions need both target classes.")

    print("\nGRAPH-ENHANCED DATASET")
    print("----------------------")
    print("Rows:", len(X))
    print("Total features:", X.shape[1])
    print("Graph features:", len(GRAPH_FEATURES))
    print("Train rows:", len(X_train))
    print("Test rows:", len(X_test))
    print("Train positives:", int(y_train.sum()))
    print("Test positives:", int(y_test.sum()))

    return X_train, X_test, y_train, y_test


def build_preprocessor(X):

    numeric_cols = X.select_dtypes(
        include=["number", "bool"]
    ).columns.tolist()

    categorical_cols = [
        col for col in X.columns if col not in numeric_cols
    ]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric_cols),
        ("categorical", categorical_pipe, categorical_cols)
    ])


def main():

    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    X_train, X_test, y_train, y_test = load_and_prepare()

    # Optuna-tuned XGBoost parameters from Phase 1
    model = XGBClassifier(
        n_estimators=349,
        max_depth=3,
        learning_rate=0.0648709439781382,
        subsample=0.9930115118381644,
        colsample_bytree=0.649372971791457,
        min_child_weight=3,
        gamma=0.9907049079942507,
        reg_alpha=1.3493821127146428,
        reg_lambda=0.14683176626722466,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )

    pipeline = Pipeline([
        ("preprocessor", build_preprocessor(X_train)),
        ("classifier", model)
    ])

    print("\nTraining graph-enhanced XGBoost...")

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "model": "XGBoost with historical graph features",
        "target": TARGET,
        "target_warning": (
            "Synthetic suspicious proxy label, "
            "not independently verified fraud."
        ),
        "split": "Chronological 80/20",
        "threshold": 0.5,
        "total_features": int(X_train.shape[1]),
        "graph_features": GRAPH_FEATURES,
        "precision": float(
            precision_score(y_test, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_test, predictions, zero_division=0)
        ),
        "f1": float(
            f1_score(y_test, predictions, zero_division=0)
        ),
        "roc_auc": float(
            roc_auc_score(y_test, probabilities)
        ),
        "average_precision": float(
            average_precision_score(y_test, probabilities)
        ),
        "confusion_matrix": confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).tolist(),
        "classification_report": classification_report(
            y_test,
            predictions,
            output_dict=True,
            zero_division=0
        )
    }

    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)

    model_path = MODEL_DIR / "xgboost_graph_enhanced.joblib"
    report_path = REPORT_DIR / "graph_enhanced_metrics.json"

    joblib.dump(pipeline, model_path)

    report_path.write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8"
    )

    print("\nGRAPH-ENHANCED MODEL RESULTS")
    print("----------------------------")
    print(f"Precision:       {metrics['precision']:.4f}")
    print(f"Recall:          {metrics['recall']:.4f}")
    print(f"F1 Score:        {metrics['f1']:.4f}")
    print(f"ROC-AUC:         {metrics['roc_auc']:.4f}")
    print(f"Average Precision: {metrics['average_precision']:.4f}")

    print("\nConfusion Matrix:")
    print(metrics["confusion_matrix"])

    print("\nModel saved:", model_path)
    print("Report saved:", report_path)


if __name__ == "__main__":
    main()
