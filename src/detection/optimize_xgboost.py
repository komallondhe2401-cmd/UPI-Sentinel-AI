
from __future__ import annotations

import json
from pathlib import Path

import joblib
import optuna

from sklearn.pipeline import Pipeline
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

from src.detection.train_supervised import (
    load_and_prepare,
    build_preprocessor,
)

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "Model"
REPORT_DIR = ROOT / "reports"


def main():

    # Load chronological training and test data
    X_train, X_test, y_train, y_test, _ = load_and_prepare()

    # Create chronological validation split from training data
    split_at = int(len(X_train) * 0.80)

    X_fit = X_train.iloc[:split_at]
    X_valid = X_train.iloc[split_at:]

    y_fit = y_train.iloc[:split_at]
    y_valid = y_train.iloc[split_at:]

    if y_fit.nunique() < 2 or y_valid.nunique() < 2:
        raise ValueError("Both training and validation need both classes.")

    # Handle class imbalance
    positives = int(y_fit.sum())
    negatives = len(y_fit) - positives
    scale_pos_weight = negatives / max(positives, 1)

    def objective(trial):

        params = {
            "n_estimators": trial.suggest_int(
                "n_estimators", 100, 600
            ),
            "max_depth": trial.suggest_int(
                "max_depth", 3, 10
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.2, log=True
            ),
            "subsample": trial.suggest_float(
                "subsample", 0.6, 1.0
            ),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", 0.6, 1.0
            ),
            "min_child_weight": trial.suggest_int(
                "min_child_weight", 1, 10
            ),
            "gamma": trial.suggest_float(
                "gamma", 0.0, 5.0
            ),
            "reg_alpha": trial.suggest_float(
                "reg_alpha", 1e-5, 10.0, log=True
            ),
            "reg_lambda": trial.suggest_float(
                "reg_lambda", 1e-5, 10.0, log=True
            ),
            "scale_pos_weight": scale_pos_weight,
            "objective": "binary:logistic",
            "eval_metric": "aucpr",
            "random_state": 42,
            "n_jobs": -1,
            "verbosity": 0,
        }

        # IMPORTANT: Apply preprocessing before XGBoost
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor(X_fit)),
            ("classifier", XGBClassifier(**params)),
        ])

        pipeline.fit(X_fit, y_fit)

        probabilities = pipeline.predict_proba(X_valid)[:, 1]

        return average_precision_score(y_valid, probabilities)

    # Run Optuna optimization
    study = optuna.create_study(
        direction="maximize",
        study_name="upi_xgboost_optimization"
    )

    print("\nStarting Optuna optimization...")

    study.optimize(objective, n_trials=30)

    print("\nBest validation Average Precision:")
    print(round(study.best_value, 4))

    print("\nBest hyperparameters:")
    for key, value in study.best_params.items():
        print(f"{key}: {value}")

    # Train final model using complete training partition
    best_params = study.best_params.copy()

    best_params.update({
        "scale_pos_weight": scale_pos_weight,
        "objective": "binary:logistic",
        "eval_metric": "aucpr",
        "random_state": 42,
        "n_jobs": -1,
        "verbosity": 0,
    })

    final_pipeline = Pipeline([
        ("preprocessor", build_preprocessor(X_train)),
        ("classifier", XGBClassifier(**best_params)),
    ])

    print("\nTraining final tuned model...")

    final_pipeline.fit(X_train, y_train)

    # Save outputs
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        final_pipeline,
        MODEL_DIR / "xgboost_optuna_tuned.joblib"
    )

    study.trials_dataframe().to_csv(
        REPORT_DIR / "optuna_xgboost_trials.csv",
        index=False
    )

    report = {
        "model": "XGBoost with Optuna",
        "optimization_trials": len(study.trials),
        "optimization_metric": "Average Precision",
        "best_validation_average_precision": study.best_value,
        "best_parameters": study.best_params,
        "test_set_used_for_tuning": False,
        "target_warning": (
            "Synthetic suspicious indicator, not independently "
            "verified fraud labels."
        ),
    }

    (REPORT_DIR / "optuna_xgboost_best.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\nOptuna optimization completed successfully!")


if __name__ == "__main__":
    main()
