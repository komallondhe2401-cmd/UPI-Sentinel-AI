
from src.genai.data_loader import get_transaction
from src.genai.model_predictor import predict_transaction
from src.genai.investigation import investigate_transaction
from src.genai.rag_pipeline import retrieve_knowledge
from src.genai.report_generator import generate_investigation_report


GRAPH_FEATURES = [
    "sender_unique_receivers_before",
    "sender_txn_count_before",
    "sender_total_sent_before",
    "receiver_unique_senders_before",
    "receiver_txn_count_before",
    "receiver_total_received_before",
    "sender_receiver_txn_count_before",
]

EXCLUDED_FIELDS = {
    "is_suspicious",
    "risk_score",
    "risk_level",
    "anomaly_pattern",
}


def investigate_by_transaction_id(transaction_id: str) -> dict:

    # 1. Retrieve transaction details
    transaction = get_transaction(transaction_id)

    if transaction is None:
        raise ValueError("Transaction not found in the dataset.")

    # 2. Generate ML prediction
    ml_prediction = predict_transaction(transaction_id)

    # 3. Extract graph features
    graph_context = {
        key: transaction[key]
        for key in GRAPH_FEATURES
        if key in transaction
    }

    # 4. Separate transaction details
    transaction_details = {
        key: value
        for key, value in transaction.items()
        if key not in GRAPH_FEATURES
        and key not in EXCLUDED_FIELDS
    }

    # 5. Retrieve relevant investigation knowledge
    question = (
        "Analyze UPI transaction patterns, account relationships, "
        "and suspicious activity for this investigation."
    )

    rag_results = retrieve_knowledge(question, k=3)

    rag_context = "\n\n".join(
        item["content"] for item in rag_results
    )

    # 6. Generate Gemini investigation
    investigation = investigate_transaction(
        transaction={
            **transaction_details,
            "Retrieved Investigation Knowledge": rag_context
        },
        ml_prediction=ml_prediction,
        graph_context=graph_context
    )

    # 7. Generate investigation report
    report_path = generate_investigation_report(
        transaction_id=transaction_id,
        ml_prediction=ml_prediction,
        investigation=investigation
    )


    # 8. Read report content
    from pathlib import Path

    report_content = Path(report_path).read_text(encoding="utf-8")

    # 9. Return structured result
    return {
        "investigation": investigation,
        "report_path": report_path,
        "report_content": report_content
    }