
from src.genai.llm import generate_response


def investigate_transaction(
    transaction: dict,
    ml_prediction: dict,
    graph_context: dict | None = None
) -> str:
    """
    Generate an AI-assisted explanation of a UPI transaction.

    The ML prediction is based on the dataset's synthetic
    suspicious label, not independently verified fraud.
    """

    if not transaction:
        raise ValueError("Transaction details are required.")

    graph_context = graph_context or {}

    prompt = f"""
You are an AI-powered UPI transaction investigation assistant.

Analyze the following transaction using only the information provided.

TRANSACTION DETAILS:
{transaction}

MACHINE LEARNING PREDICTION:
{ml_prediction}

GRAPH ANALYTICS:
{graph_context}

Instructions:
1. Summarize the transaction in simple language.
2. Explain the ML prediction and risk indicators.
3. Identify relevant account relationship patterns.
4. Highlight any unusual behaviour supported by the data.
5. Suggest what an investigator should check next.
6. Clearly distinguish model predictions from confirmed fraud.
7. Do not invent missing information.
8. If information is insufficient, say so.

Use these headings:
- Transaction Summary
- ML Prediction
- Graph-Based Observations
- Investigation Recommendations
- Limitations

Remember: A suspicious prediction does not prove fraud.
"""

    return generate_response(prompt)
