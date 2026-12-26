
from fastapi import FastAPI


from fastapi import HTTPException
from src.genai.model_predictor import predict_transaction

from src.genai.investigation_service import investigate_by_transaction_id

from src.genai.data_loader import get_transaction

import math

app = FastAPI(
    title="UPI Sentinel AI API",
    description="AI-powered UPI fraud detection and investigation system",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "message": "Welcome to UPI Sentinel AI API",
        "status": "running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "UPI Sentinel AI"
    }


@app.get("/transactions/{transaction_id}/predict")
def predict_api(transaction_id: str):

    try:
        result = predict_transaction(transaction_id)
        return {
            "status": "success",
            "data": result
        }

    except ValueError as error:
        raise HTTPException(
            status_code=404,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )

@app.get("/transactions/{transaction_id}/investigate")
def investigate_api(transaction_id: str):
    try:
        result = investigate_by_transaction_id(transaction_id)

        return {
            "status": "success",
            "transaction_id": transaction_id,
            "investigation": result["investigation"],
            "report_content": result["report_content"]
        }

    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error))

    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))

@app.get("/transactions/{transaction_id}/details")
def transaction_details_api(transaction_id: str):
    try:
        transaction = get_transaction(transaction_id)

        if transaction is None:
            raise HTTPException(
                status_code=404,
                detail="Transaction not found in the dataset."
            )

        # Convert NaN and infinite values into JSON-compatible None
        clean_transaction = {}

        for key, value in transaction.items():
            if isinstance(value, float) and not math.isfinite(value):
                clean_transaction[key] = None
            else:
                clean_transaction[key] = value

        return {
            "status": "success",
            "data": clean_transaction
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))