
import pandas as pd
from collections import defaultdict
from pathlib import Path

DATA_PATH = Path("Dataset/upi_transaction.csv")
OUTPUT_PATH = Path("reports/graph_transaction_features.csv")


def generate_graph_features():

    df = pd.read_csv(DATA_PATH)

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    if df["timestamp"].isna().any():
        raise ValueError("Some timestamps could not be parsed.")

    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)

    # Historical account activity
    sender_receivers = defaultdict(set)
    receiver_senders = defaultdict(set)

    sender_txn_count = defaultdict(int)
    receiver_txn_count = defaultdict(int)

    sender_total_sent = defaultdict(float)
    receiver_total_received = defaultdict(float)

    pair_txn_count = defaultdict(int)

    features = []

    for row in df.itertuples(index=False):

        sender = str(row.sender_id)
        receiver = str(row.receiver_id)
        amount = float(row.amount_inr)

        # Capture historical features BEFORE updating activity
        features.append({
            "transaction_id": row.transaction_id,

            "sender_unique_receivers_before":
                len(sender_receivers[sender]),

            "sender_txn_count_before":
                sender_txn_count[sender],

            "sender_total_sent_before":
                sender_total_sent[sender],

            "receiver_unique_senders_before":
                len(receiver_senders[receiver]),

            "receiver_txn_count_before":
                receiver_txn_count[receiver],

            "receiver_total_received_before":
                receiver_total_received[receiver],

            "sender_receiver_txn_count_before":
                pair_txn_count[(sender, receiver)]
        })

        # Update historical activity after capturing features
        sender_receivers[sender].add(receiver)
        receiver_senders[receiver].add(sender)

        sender_txn_count[sender] += 1
        receiver_txn_count[receiver] += 1

        sender_total_sent[sender] += amount
        receiver_total_received[receiver] += amount

        pair_txn_count[(sender, receiver)] += 1

    feature_df = pd.DataFrame(features)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    feature_df.to_csv(OUTPUT_PATH, index=False)

    print("\nGRAPH FEATURE GENERATION RESULTS")
    print("--------------------------------")
    print("Transactions processed:", len(feature_df))
    print("Graph features generated:", len(feature_df.columns) - 1)
    print("Missing values:", feature_df.isnull().sum().sum())

    print("\nFEATURE PREVIEW")
    print(feature_df.head(10).to_string(index=False))

    print("\nSaved to:", OUTPUT_PATH)


if __name__ == "__main__":
    generate_graph_features()
