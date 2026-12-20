
import json
from pathlib import Path

import joblib

from src.detection.train_supervised import (
    load_and_prepare,
    evaluate,
)

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "Model" / "xgboost_optuna_tuned.joblib"
REPORT_DIR = ROOT / "reports"


def main():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Tuned XGBoost model not found. Run Optuna optimization first."
        )

    # Load untouched test data
    X_train, X_test, y_train, y_test, _ = load_and_prepare()

    # Load optimized model
    model = joblib.load(MODEL_PATH)

    print("\nEvaluating Optuna-tuned XGBoost...")

    metrics = evaluate(
        "xgboost_optuna_tuned",
        model,
        X_test,
        y_test
    )

    print("\nTest Results:")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1 Score: {metrics['f1']:.4f}")
    print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
    print(
        "Average Precision:",
        f"{metrics['pr_auc_average_precision']:.4f}"
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report_path = REPORT_DIR / "optuna_xgboost_test_metrics.json"

    report = {
        "model": "Optuna-tuned XGBoost",
        "test_set": "Chronological final 20%",
        "target_warning": (
            "Synthetic suspicious indicator, not independently "
            "verified fraud labels."
        ),
        "metrics": metrics,
    }

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print(f"\nSaved evaluation: {report_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
