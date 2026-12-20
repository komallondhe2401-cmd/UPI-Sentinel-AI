from src.genai.rag_pipeline import answer_with_rag

if __name__ == "__main__":

    question = (
        "What does multiple senders transferring "
        "money to one receiver indicate in UPI fraud investigation?"
    )

    print("\nRAG-POWERED AI INVESTIGATION ASSISTANT")
    print("=" * 50)

    answer = answer_with_rag(question)

    print("\nGEMINI RESPONSE")
    print("-" * 50)
    print(answer)