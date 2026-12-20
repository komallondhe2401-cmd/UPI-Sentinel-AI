
from src.genai.data_loader import get_transaction

if __name__ == "__main__":
    transaction_id = input("Enter Transaction ID: ").strip()

    transaction = get_transaction(transaction_id)

    if transaction is None:
        print("Transaction not found.")
    else:
        print("\nTRANSACTION FOUND")
        print("=" * 40)

        for key, value in transaction.items():
            print(f"{key}: {value}")
