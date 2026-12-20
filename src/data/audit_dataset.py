"""Audit the original UPI dataset before model training.

Run from the repository root:
    python -m src.data.audit_dataset
"""
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "Dataset" / "upi_transaction.csv"
REPORT_PATH = ROOT / "reports" / "dataset_audit.json"


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    report = {
        "file": str(DATA_PATH.relative_to(ROOT)),
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_transaction_ids": (
            int(df["transaction_id"].duplicated().sum())
            if "transaction_id" in df else None
        ),
        "missing_values": {
            k: int(v) for k, v in
            df.isna().sum().sort_values(ascending=False).items()
            if v > 0
        },
        "target": None,
        "timestamp_range": None,
    }

    if "is_suspicious" in df:
        counts = df["is_suspicious"].value_counts(dropna=False)
        report["target"] = {
            "column": "is_suspicious",
            "counts": {str(k): int(v) for k, v in counts.items()},
            "positive_rate": float(df["is_suspicious"].mean()),
            "interpretation": (
                "Synthetic suspicious indicator; not independently verified "
                "ground-truth fraud labels."
            ),
        }

    if "timestamp" in df:
        ts = pd.to_datetime(df["timestamp"], dayfirst=True, errors="coerce")
        report["timestamp_range"] = {
            "valid_rows": int(ts.notna().sum()),
            "min": str(ts.min()),
            "max": str(ts.max()),
        }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nSaved audit report: {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
