
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "Dataset" / "upi_transaction.csv"

GRAPH_DATA_PATH = (
    ROOT / "Dataset" / "upi_transaction_with_graph_features.csv"
)


def load_transactions():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    return pd.read_csv(DATA_PATH)


def load_graph_transactions():
    if not GRAPH_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Graph dataset not found: {GRAPH_DATA_PATH}"
        )

    return pd.read_csv(GRAPH_DATA_PATH)


def get_transaction(transaction_id: str):
    """Find one transaction and its graph features."""

    if not transaction_id or not transaction_id.strip():
        raise ValueError("Transaction ID cannot be empty.")

    df = load_graph_transactions()

    if "transaction_id" not in df.columns:
        raise KeyError("transaction_id column not found.")

    result = df[
        df["transaction_id"].astype(str) == transaction_id.strip()
    ]

    if result.empty:
        return None

    transaction = result.iloc[0].to_dict()

    # Remove internal identifiers and synthetic target from
    # the context sent to the GenAI assistant.
    transaction.pop("is_suspicious", None)

    return transaction
