
from src.genai.report_generator import (
    generate_investigation_report
)

if __name__ == "__main__":

    sample_prediction = {
        "transaction_id": "TXN_TEST_001",
        "prediction": "Suspicious",
        "suspicious_probability": 94.5,
        "model": "Graph-Enhanced XGBoost"
    }

    sample_investigation = """
    ## Transaction Summary

    Illustrative test investigation.

    ## Investigation Recommendations

    Verify transaction history and account relationships.
    """

    path = generate_investigation_report(
        transaction_id="TXN_TEST_001",
        ml_prediction=sample_prediction,
        investigation=sample_investigation
    )

    print("\nREPORT GENERATED SUCCESSFULLY")
    print("Saved at:", path)
