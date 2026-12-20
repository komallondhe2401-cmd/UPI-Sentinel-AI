
import json
import joblib
import optuna
import lightgbm as lgb

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.metrics import average_precision_score

from src.detection.train_supervised import (
    load_and_prepare,
    build_preprocessor
)


# --------------------------------------------------
# 1. Load dataset
# --------------------------------------------------

X_train, X_test, y_train, y_test, feature_names = load_and_prepare()

# Chronological validation split within training data
split_index = int(len(X_train) * 0.80)

X_fit = X_train.iloc[:split_index]
X_val = X_train.iloc[split_index:]

y_fit = y_train.iloc[:split_index]
y_val = y_train.iloc[split_index:]

print("Training rows:", len(X_fit))
print("Validation rows:", len(X_val))
print("Untouched test rows:", len(X_test))


# --------------------------------------------------
# 2. Calculate class imbalance
# --------------------------------------------------

positive_count = int(y_fit.sum())
negative_count = len(y_fit) - positive_count

scale_pos_weight = negative_count / positive_count


# --------------------------------------------------
# 3. Optuna objective
# --------------------------------------------------

def objective(trial):

    params = {
        "n_estimators": trial.suggest_int(
            "n_estimators", 100, 600
        ),
        "max_depth": trial.suggest_int(
            "max_depth", 3, 12
        ),
        "learning_rate": trial.suggest_float(
            "learning_rate", 0.01, 0.2, log=True
        ),
        "num_leaves": trial.suggest_int(
            "num_leaves", 15, 100
        ),
        "min_child_samples": trial.suggest_int(
            "min_child_samples", 10, 100
        ),
        "subsample": trial.suggest_float(
            "subsample", 0.6, 1.0
        ),
        "colsample_bytree": trial.suggest_float(
            "colsample_bytree", 0.6, 1.0
        ),
        "reg_alpha": trial.suggest_float(
            "reg_alpha", 1e-5, 10.0, log=True
        ),
        "reg_lambda": trial.suggest_float(
            "reg_lambda", 1e-5, 10.0, log=True
        ),
        "scale_pos_weight": scale_pos_weight,
        "objective": "binary",
        "metric": "average_precision",
        "random_state": 42,
        "n_jobs": -1,
        "verbosity": -1
    }

    preprocessor = build_preprocessor(X_fit)

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", lgb.LGBMClassifier(**params))
    ])

    model.fit(X_fit, y_fit)

    probabilities = model.predict_proba(X_val)[:, 1]

    score = average_precision_score(y_val, probabilities)

    return score


# --------------------------------------------------
# 4. Run Optuna optimization
# --------------------------------------------------

study = optuna.create_study(
    direction="maximize",
    study_name="LightGBM_UPI_Fraud_Optimization"
)

study.optimize(objective, n_trials=30)


# --------------------------------------------------
# 5. Train final model on full training data
# --------------------------------------------------

best_params = study.best_params

best_params.update({
    "scale_pos_weight": (
        (len(y_train) - int(y_train.sum())) / int(y_train.sum())
    ),
    "objective": "binary",
    "metric": "average_precision",
    "random_state": 42,
    "n_jobs": -1,
    "verbosity": -1
})

final_model = Pipeline([
    ("preprocessor", build_preprocessor(X_train)),
    ("classifier", lgb.LGBMClassifier(**best_params))
])

final_model.fit(X_train, y_train)


# --------------------------------------------------
# 6. Save model and reports
# --------------------------------------------------

Path("Model").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)

joblib.dump(
    final_model,
    "Model/lightgbm_optuna_tuned.joblib"
)

study.trials_dataframe().to_csv(
    "reports/optuna_lightgbm_trials.csv",
    index=False
)

report = {
    "model": "LightGBM with Optuna",
    "optimization_trials": 30,
    "optimization_metric": "Average Precision",
    "best_validation_average_precision": study.best_value,
    "best_parameters": study.best_params,
    "test_set_used_for_tuning": False,
    "target_warning": (
        "Synthetic suspicious indicator, "
        "not independently verified fraud labels."
    )
}

with open(
    "reports/optuna_lightgbm_best.json",
    "w"
) as file:
    json.dump(report, file, indent=4)

print("\nOPTUNA LIGHTGBM OPTIMIZATION COMPLETE")
print("Best validation Average Precision:", study.best_value)
print("\nBest Parameters:")
print(study.best_params)

print("\nModel saved: Model/lightgbm_optuna_tuned.joblib")
print("Reports saved in: reports/")
