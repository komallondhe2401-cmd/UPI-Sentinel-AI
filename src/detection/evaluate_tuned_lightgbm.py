
import json
import joblib

from pathlib import Path
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

from src.detection.train_supervised import load_and_prepare


# 1. Load test data
X_train, X_test, y_train, y_test, feature_names = load_and_prepare()

# 2. Load tuned LightGBM model
model = joblib.load("Model/lightgbm_optuna_tuned.joblib")

print("\nEvaluating Optuna-tuned LightGBM...")

# 3. Generate predictions
probabilities = model.predict_proba(X_test)[:, 1]
predictions = (probabilities >= 0.5).astype(int)

# 4. Calculate evaluation metrics
results = {
    "model": "Optuna-tuned LightGBM",
    "precision": precision_score(y_test, predictions, zero_division=0),
    "recall": recall_score(y_test, predictions, zero_division=0),
    "f1_score": f1_score(y_test, predictions, zero_division=0),
    "roc_auc": roc_auc_score(y_test, probabilities),
    "average_precision": average_precision_score(y_test, probabilities),
    "confusion_matrix": confusion_matrix(
        y_test, predictions
    ).tolist(),
    "test_set_used_for_tuning": False,
    "target_warning": "Synthetic suspicious indicator, not independently verified fraud labels."
}

# 5. Display results
print("\nTest Results:")
print(f"Precision:         {results['precision']:.4f}")
print(f"Recall:            {results['recall']:.4f}")
print(f"F1 Score:          {results['f1_score']:.4f}")
print(f"ROC-AUC:           {results['roc_auc']:.4f}")
print(f"Average Precision: {results['average_precision']:.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

# 6. Save evaluation report
Path("reports").mkdir(exist_ok=True)

with open("reports/lightgbm_optuna_test_metrics.json", "w") as file:
    json.dump(results, file, indent=4)

print("\nEvaluation report saved:")
print("reports/lightgbm_optuna_test_metrics.json")
