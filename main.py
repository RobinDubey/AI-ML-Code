
import pandas as pd
import joblib

from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# 1. Initialize FastAPI
app = FastAPI(
    title="Loan Prediction API",
    description="API for predicting loan approval using Logistic Regression",
    version="1.0.0"
)

# 2. Load Trained Model
MODEL_PATH = Path(__file__).parent / "loan_prediction_model.pkl"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )

model = joblib.load(MODEL_PATH)

# 3. Define Input Schema
class LoanApplication(BaseModel):

    Gender: str = Field(example="Male")
    Married: str = Field(example="Yes")
    Dependents: str = Field(example="0")
    Education: str = Field(example="Graduate")
    Self_Employed: str = Field(example="No")

    ApplicantIncome: float = Field(example=5000)
    CoapplicantIncome: float = Field(example=2000)

    LoanAmount: float = Field(example=150)
    Loan_Amount_Term: float = Field(example=360)

    Credit_History: float = Field(example=1.0)
    Property_Area: str = Field(example="Urban")


# 4. Home Endpoint
@app.get("/")
def home():

    return {
        "message": "Loan Prediction API is running successfully!",
        "model": "Logistic Regression",
        "status": "Active"
    }


# 5. Model Information Endpoint
@app.get("/model-info")
def model_info():

    return {
        "model_name": "Logistic Regression",
        "model_file": "loan_prediction_model.pkl",
        "model_loaded": True,
        "prediction_classes": {
            "0": "Rejected",
            "1": "Approved"
        }
    }


# 6. Loan Prediction Endpoint
@app.post("/predict")
def predict_loan(data: LoanApplication):

    try:

        # Convert Input into DataFrame
        input_data = pd.DataFrame([
            data.model_dump()
        ])

        # Predict Loan Status
        prediction = model.predict(input_data)[0]

        # Predict Probability
        probabilities = model.predict_proba(input_data)[0]

        # Get Probability of Approval
        approval_probability = float(probabilities[1]) * 100

        # Get Probability of Rejection
        rejection_probability = float(probabilities[0]) * 100

        # Convert Prediction into Label
        loan_status = (
            "Approved" if prediction == 1 else "Rejected"
        )

        return {
            "success": True,
            "loan_status": loan_status,
            "prediction": int(prediction),
            "approval_probability": round(
                approval_probability, 2
            ),
            "rejection_probability": round(
                rejection_probability, 2
            )
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# 7. Health Check Endpoint
@app.get("/health")
def health_check():

    return {
        "status": "Healthy",
        "model_loaded": True
    }
