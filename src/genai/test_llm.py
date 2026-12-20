
from src.genai.llm import generate_response

if __name__ == "__main__":
    prompt = """
    You are an AI assistant for a UPI transaction fraud
    investigation platform.

    Explain in simple words what a suspicious UPI transaction is.
    Keep the answer within 5 sentences.
    """

    response = generate_response(prompt)

    print("\nGEMINI CONNECTION SUCCESSFUL")
    print("----------------------------")
    print(response)
