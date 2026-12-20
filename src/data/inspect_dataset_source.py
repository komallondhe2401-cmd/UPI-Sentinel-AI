
import pandas as pd

path = "Dataset/upi_transaction.csv"
df = pd.read_csv(path)

print("\nDATASET SHAPE:")
print(df.shape)

print("\nALL COLUMNS:")
for col in df.columns:
    print(col, ":", df[col].dtype)

print("\nTARGET DISTRIBUTION:")
print(df["is_suspicious"].value_counts(dropna=False))

print("\nSUSPICIOUS RECORDS:")
print(
    df[df["is_suspicious"] == 1]
    .head(10)
    .to_string(index=False)
)

print("\nNORMAL RECORDS:")
print(
    df[df["is_suspicious"] == 0]
    .head(10)
    .to_string(index=False)
)

print("\nANOMALY-RELATED COLUMNS:")
for col in df.columns:
    if any(word in col.lower() for word in [
        "risk", "anomaly", "fraud", "suspicious", "outlier"
    ]):
        print(col)

