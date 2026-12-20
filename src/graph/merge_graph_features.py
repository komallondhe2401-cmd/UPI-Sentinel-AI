
import pandas as pd
from pathlib import Path

DATA_PATH = Path("Dataset/upi_transaction.csv")
FEATURE_PATH = Path("reports/graph_transaction_features.csv")
OUTPUT_PATH = Path("Dataset/upi_transaction_with_graph_features.csv")


def merge_features():

    df = pd.read_csv(DATA_PATH)
    graph_features = pd.read_csv(FEATURE_PATH)

    merged_df = df.merge(
        graph_features,
        on="transaction_id",
        how="left",
        validate="one_to_one"
    )

    if len(merged_df) != len(df):
        raise ValueError("Transaction count changed during merge.")

    if merged_df["sender_txn_count_before"].isna().any():
        raise ValueError("Missing graph features detected.")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    merged_df.to_csv(OUTPUT_PATH, index=False)

    print("\nGRAPH FEATURE MERGING RESULTS")
    print("--------------------------------")
    print("Original transactions:", len(df))
    print("Merged transactions:", len(merged_df))
    print("Original columns:", len(df.columns))
    print("Merged columns:", len(merged_df.columns))
    print("New graph features:", len(merged_df.columns) - len(df.columns))
    print("Missing values:", merged_df.isnull().sum().sum())
    print("\nSaved to:", OUTPUT_PATH)


if __name__ == "__main__":
    merge_features()
