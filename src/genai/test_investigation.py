
from src.genai.investigation import investigate_transaction

transaction = {
    "transaction_id": "TXN_TEST_001",
    "amount_inr": 25000,
    "transaction_type": "P2P",
    "payment_method": "UPI"
}

ml_prediction = {
    "prediction": "Suspicious",
    "risk_score": 85,
    "model": "XGBoost"
}

graph_context = {
    "sender_unique_receivers_before": 18,
    "sender_txn_count_before": 45,
    "receiver_unique_senders_before": 12
}

if __name__ == "__main__":
    result = investigate_transaction(
        transaction,
        ml_prediction,
        graph_context
    )

    print("\nAI INVESTIGATION REPORT")
    print("=" * 50)
    print(result)
