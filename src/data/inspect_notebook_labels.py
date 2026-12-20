
import json
from pathlib import Path

notebook_path = Path("Notebook/upi_transaction_file.ipynb")

with open(notebook_path, "r", encoding="utf-8") as f:
    notebook = json.load(f)

keywords = [
    "is_suspicious",
    "anomaly_pattern",
    "risk_score",
    "is_anomaly",
    "fraud",
    "suspicious"
]

print("\nSearching notebook code cells...\n")

for index, cell in enumerate(notebook["cells"]):
    if cell.get("cell_type") != "code":
        continue

    source = "".join(cell.get("source", []))

    if any(word in source.lower() for word in keywords):
        print("=" * 70)
        print(f"CELL NUMBER: {index}")
        print("=" * 70)
        print(source)
        print()
