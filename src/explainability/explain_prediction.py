"""Generate a local SHAP explanation for one test transaction.

Run from the repository root:
    python -m src.explainability.explain_prediction --model xgboost

The explanation describes the model's prediction of the synthetic suspicious
indicator; it is not proof that the transaction is fraudulent.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from src.detection.train_supervised import (
    DATA_PATH, MODEL_DIR, REPORT_DIR, load_and_prepare,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["xgboost", "lightgbm"], default="xgboost")
    parser.add_argument("--row", type=int, default=0,
                        help="Zero-based row index in the chronological test partition.")
    args = parser.parse_args()

    _, X_test, _, y_test, _ = load_and_prepare()
    if args.row < 0 or args.row >= len(X_test):
        raise ValueError(f"--row must be between 0 and {len(X_test)-1}")

    model_path = MODEL_DIR / f"{args.model}_proxy_label.joblib"
    pipeline = joblib.load(model_path)
    sample = X_test.iloc[[args.row]]

    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    transformed = preprocessor.transform(sample)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    feature_names = preprocessor.get_feature_names_out()
    explainer = shap.TreeExplainer(classifier)
    shap_values = explainer.shap_values(transformed)

    if isinstance(shap_values, list):
        row_values = np.asarray(shap_values[-1])[0]
    else:
        shap_values = np.asarray(shap_values)
        if shap_values.ndim == 3:
            row_values = shap_values[0, :, -1]
        else:
            row_values = shap_values[0]

    contributions = pd.DataFrame({
        "feature": feature_names,
        "shap_value": row_values,
        "absolute_impact": np.abs(row_values),
    }).sort_values("absolute_impact", ascending=False)

    probability = float(pipeline.predict_proba(sample)[0, 1])
    result = {
        "model": args.model,
        "test_row_index": args.row,
        "synthetic_suspicious_label": int(y_test.iloc[args.row]),
        "predicted_suspicious_probability": probability,
        "top_features": contributions.head(10)[
            ["feature", "shap_value"]
        ].to_dict(orient="records"),
        "warning": (
            "SHAP explains this model's prediction of a synthetic suspicious "
            "indicator; it does not establish confirmed fraud."
        ),
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    output = REPORT_DIR / f"shap_{args.model}_row_{args.row}.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"\nSaved explanation: {output.relative_to(Path(__file__).resolve().parents[2])}")


if __name__ == "__main__":
    main()
