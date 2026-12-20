
import pandas as pd

df = pd.read_csv("Dataset/upi_transaction.csv")

print("\nRISK SCORE BY TARGET:")
print(
    df.groupby("is_suspicious")["risk_score"]
    .describe()
)

print("\nRISK LEVEL VS TARGET:")
print(pd.crosstab(
    df["risk_level"],
    df["is_suspicious"],
    normalize="index"
).round(3))

print("\nANOMALY PATTERN VS TARGET:")
print(pd.crosstab(
    df["anomaly_pattern"],
    df["is_suspicious"],
    normalize="index"
).round(3))

print("\nTARGET VS RISK SCORE THRESHOLDS:")
for threshold in [20, 30, 40, 50, 60, 70]:
    prediction = (df["risk_score"] >= threshold).astype(int)

    accuracy = (prediction == df["is_suspicious"]).mean()

    print(
        f"Threshold {threshold}: "
        f"Agreement = {accuracy:.4f}"
    )
