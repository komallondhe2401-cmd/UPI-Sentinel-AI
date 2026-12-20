
import pandas as pd
import numpy as np

from src.detection.train_supervised import load_and_prepare

X_train, X_test, y_train, y_test, feature_names = load_and_prepare()

data = X_train.copy()
data["is_suspicious"] = y_train.values

print("\nTarget distribution:")
print(data["is_suspicious"].value_counts(normalize=True))

print("\nNumeric feature correlations with target:")

numeric_cols = data.select_dtypes(include=np.number).columns

correlations = (
    data[numeric_cols]
    .corr()["is_suspicious"]
    .drop("is_suspicious")
    .sort_values(key=abs, ascending=False)
)

print(correlations.head(20).to_string())

print("\nCategorical feature suspicious rates:")

categorical_cols = data.select_dtypes(
    include=["object", "category"]
).columns

for col in categorical_cols:
    print(f"\n{col}")
    print(
        data.groupby(col, observed=True)["is_suspicious"]
        .agg(["count", "mean"])
        .sort_values("mean", ascending=False)
        .head(10)
    )
