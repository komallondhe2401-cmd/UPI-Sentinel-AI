
from pathlib import Path
from datetime import datetime
import re


ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "reports" / "investigations"


def generate_investigation_report(
    transaction_id: str,
    ml_prediction: dict,
    investigation: str
) -> str:

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    safe_id = re.sub(
        r"[^A-Za-z0-9_-]",
        "_",
        transaction_id
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    report_path = REPORT_DIR / (
        f"investigation_{safe_id}_{timestamp}.md"
    )

    report_content = f"""# UPI Transaction Investigation Report

## Transaction Information

- Transaction ID: {transaction_id}
- Investigation Date: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

## Machine Learning Prediction

- Model: {ml_prediction.get("model", "Unknown")}
- Prediction: {ml_prediction.get("prediction", "Unknown")}
- Suspicious Probability: {ml_prediction.get("suspicious_probability", "N/A")}%

## AI Investigation

{investigation}

## Important Disclaimer

This report contains AI-assisted analysis and a machine learning
prediction based on a synthetic dataset label. A suspicious
prediction does not establish confirmed financial fraud.
Human verification is required.

"""

    report_path.write_text(
        report_content,
        encoding="utf-8"
    )

    return str(report_path)
