"""Train leakage-aware baseline classifiers on the synthetic suspicious flag.

Run from the repository root:
    python -m src.detection.train_supervised

Important:
    is_suspicious is a synthetic proxy label in this dataset. The resulting
    models predict that indicator, not independently confirmed real fraud.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "Dataset" / "upi_transaction.csv"
MODEL_DIR = ROOT / "Model"
REPORT_DIR = ROOT / "reports"
TARGET = "is_suspicious"

# IDs and direct identifiers should not be model inputs.
IDENTIFIER_COLUMNS = {
    "transaction_id", "utr_number", "sender_id", "sender_vpa",
    "receiver_id", "receiver_vpa", "device_id",
}
# These fields are labels, rule outputs, or post-decision outputs.
LEAKAGE_COLUMNS = {
    TARGET, "risk_score", "risk_level", "anomaly_pattern",
    "final_risk_score", "final_risk_level", "iqr_outlier",
    "anomaly_prediction", "is_anomaly", "time_anomaly",
    "previous_device", "device_change",
}
# Avoid features that may only be known after transaction processing.
POST_EVENT_COLUMNS = {"txn_status", "failure_reason"}


def load_and_prepare() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, list[str]]:
    df = pd.read_csv(DATA_PATH)

    if TARGET not in df:
        raise ValueError(f"Required target column '{TARGET}' is missing.")
    if df[TARGET].isna().any():
        raise ValueError(f"Target '{TARGET}' contains missing values.")

    y = df[TARGET].astype(int)
    if set(y.unique()) != {0, 1}:
        raise ValueError(f"Expected binary target 0/1; found {sorted(y.unique())}")

    # Keep time for a chronological split, but do not feed raw timestamps
    # directly to the model.
    ts = pd.to_datetime(df.get("timestamp"), dayfirst=True, errors="coerce")
    if ts.isna().any():
        raise ValueError("Some timestamps could not be parsed; inspect the source CSV.")

    df = df.copy()
    df["event_hour"] = ts.dt.hour
    df["event_dayofweek"] = ts.dt.dayofweek
    df["event_month"] = ts.dt.month
    df["event_day"] = ts.dt.day

    drop_cols = (
        IDENTIFIER_COLUMNS | LEAKAGE_COLUMNS | POST_EVENT_COLUMNS | {"timestamp"}
    )
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # Exclude any remaining fully empty columns.
    X = X.dropna(axis=1, how="all")

    # Sort features and labels in the same chronological order.
    order = np.argsort(ts.to_numpy(), kind="stable")
    X = X.iloc[order].reset_index(drop=True)
    y = y.iloc[order].reset_index(drop=True)
    ts = ts.iloc[order].reset_index(drop=True)

    # A chronological split is more realistic than randomly mixing future
    # transactions into the training set.
    split_at = int(len(X) * 0.80)
    X_train, X_test = X.iloc[:split_at], X.iloc[split_at:]
    y_train, y_test = y.iloc[:split_at], y.iloc[split_at:]

    if y_train.nunique() < 2 or y_test.nunique() < 2:
        raise ValueError("Both chronological train and test partitions need both classes.")

    print(f"Rows: {len(X)} | Features: {X.shape[1]}")
    print(f"Train: {len(X_train)} | positives: {int(y_train.sum())}")
    print(f"Test:  {len(X_test)} | positives: {int(y_test.sum())}")
    print("Excluded columns:", sorted(drop_cols.intersection(df.columns)))

    return X_train, X_test, y_train, y_test, X.columns.tolist()


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric_cols),
        ("categorical", categorical_pipe, categorical_cols),
    ])


def evaluate(
    name: str, model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series
) -> dict[str, Any]:
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    return {
        "model": name,
        "threshold": 0.5,
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "pr_auc_average_precision": float(average_precision_score(y_test, probabilities)),
        "confusion_matrix_tn_fp_fn_tp": confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).ravel().tolist(),
        "classification_report": classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        ),
    }


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    X_train, X_test, y_train, y_test, _ = load_and_prepare()
    positives = int(y_train.sum())
    negatives = int(len(y_train) - positives)
    scale_pos_weight = negatives / max(positives, 1)

    models = {
        "xgboost": XGBClassifier(
            n_estimators=350,
            max_depth=5,
            learning_rate=0.04,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
            min_child_weight=2,
            objective="binary:logistic",
            eval_metric="logloss",
            scale_pos_weight=scale_pos_weight,
            random_state=42,
            n_jobs=-1,
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=350,
            learning_rate=0.04,
            num_leaves=24,
            max_depth=-1,
            class_weight="balanced",
            reg_lambda=2.0,
            random_state=42,
            n_jobs=-1,
            verbosity=-1,
        ),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    results = []

    for name, estimator in models.items():
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor(X_train)),
            ("classifier", estimator),
        ])
        print(f"\nTraining {name}...")
        pipeline.fit(X_train, y_train)
        metrics = evaluate(name, pipeline, X_test, y_test)
        results.append(metrics)

        model_path = MODEL_DIR / f"{name}_proxy_label.joblib"
        joblib.dump(pipeline, model_path)
        print(
            f"{name}: PR-AUC={metrics['pr_auc_average_precision']:.4f} | "
            f"Recall={metrics['recall']:.4f} | F1={metrics['f1']:.4f}"
        )
        print(f"Saved: {model_path.relative_to(ROOT)}")

    summary = {
        "dataset": "Dataset/upi_transaction.csv",
        "target": TARGET,
        "target_warning": (
            "Synthetic suspicious indicator, not independently verified fraud labels."
        ),
        "split": "Chronological 80/20 split",
        "threshold": 0.5,
        "results": results,
    }
    report_path = REPORT_DIR / "supervised_baseline_metrics.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved metrics: {report_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
