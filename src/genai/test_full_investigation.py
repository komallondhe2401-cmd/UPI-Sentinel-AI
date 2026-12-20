
from src.genai.investigation_service import (
    investigate_by_transaction_id
)

if __name__ == "__main__":
    transaction_id = input(
        "Enter an actual UPI Transaction ID: "
    ).strip()

    try:
        report = investigate_by_transaction_id(transaction_id)

        print("\n" + "=" * 60)
        print("UPI SENTINEL AI - INVESTIGATION REPORT")
        print("=" * 60)

        print(report)

        print("\n" + "=" * 60)

    except Exception as error:
        print(f"\nInvestigation failed: {error}")
