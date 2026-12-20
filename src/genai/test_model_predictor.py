
from src.genai.model_predictor import predict_transaction

if __name__ == "__main__":
    transaction_id = input("Enter Transaction ID: ").strip()

    try:
        result = predict_transaction(transaction_id)

        print("\nREAL MODEL PREDICTION")
        print("=" * 45)

        for key, value in result.items():
            print(f"{key}: {value}")

    except Exception as error:
        print(f"Error: {error}")
