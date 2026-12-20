
from src.genai.rag_pipeline import (
    build_vector_database,
    retrieve_knowledge
)

if __name__ == "__main__":

    build_vector_database()

    question = (
        "What does multiple senders transferring money "
        "to one receiver indicate?"
    )

    results = retrieve_knowledge(question)

    print("\nRETRIEVED INVESTIGATION KNOWLEDGE")
    print("=" * 50)

    for index, result in enumerate(results, start=1):
        print(f"\nResult {index}")
        print("-" * 40)
        print(result["content"])
        print("Source:", result["source"])
