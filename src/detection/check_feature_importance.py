
import joblib
import pandas as pd

from src.detection.train_supervised import load_and_prepare

MODEL_PATH = "Model/xgboost_optuna_tuned.joblib"

print("Loading dataset...")
X_train, X_test, y_train, y_test, feature_names = load_and_prepare()

print("Loading tuned XGBoost model...")
pipeline = joblib.load(MODEL_PATH)

preprocessor = pipeline.named_steps["preprocessor"]
classifier = pipeline.named_steps["classifier"]

transformed_features = preprocessor.get_feature_names_out()
importance_values = classifier.feature_importances_

importance_df = pd.DataFrame({
    "feature": transformed_features,
    "importance": importance_values
})

importance_df = importance_df.sort_values(
    by="importance",
    ascending=False
)

print("\nTop 20 Important Features:")
print(importance_df.head(20).to_string(index=False))

importance_df.to_csv(
    "reports/xgboost_feature_importance.csv",
    index=False
)

print("\nSaved: reports/xgboost_feature_importance.csv")
